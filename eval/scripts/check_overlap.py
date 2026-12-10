"""Automated zero-overlap checker for held-out eval corpora against training/validation data.

Checks three overlap tiers against all training/val files (Leipzig, OpenSubtitles, Tatoeba,
and gt/scratch validation splits), plus internal duplicate sentences within/across eval corpora:
  1. Exact sentence match (NFC-normalized, stripped)
  2. Normalized sentence match (lowercase, NFKD diacritics stripped, non-alnum -> single space)
  3. 6-word normalized shingle match (any contiguous 6-word window of normalized tokens)

Usage:
    uv run python scripts/check_overlap.py
    uv run python scripts/check_overlap.py --langs en,es,fr,de,pt,it,ro,en_ro
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = EVAL_DIR / "corpus"
DEFAULT_LANGS = ["en", "es", "fr", "de", "pt", "it", "ro", "en_ro"]
NG_SRC = EVAL_DIR.parent / "build" / "ng-src"
DEFAULT_TRAIN_GLOBS = [
    str(NG_SRC / "leipzig" / "*.txt"),
    str(NG_SRC / "os" / "*.txt"),
    str(NG_SRC / "tatoeba" / "*.tsv"),
]
SHINGLE_K = 6
CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB byte-range chunks for parallel scanning


def _build_norm_tables() -> tuple[dict[int, str], dict[int, str]]:
    ascii_tbl: dict[int, str] = {}
    for cp in range(128):
        ch = chr(cp)
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            ascii_tbl[cp] = ch
        elif "A" <= ch <= "Z":
            ascii_tbl[cp] = ch.lower()
        else:
            ascii_tbl[cp] = " "

    bmp_tbl: dict[int, str] = dict(ascii_tbl)
    for cp in range(128, 0x3000):
        ch = chr(cp)
        if unicodedata.category(ch) == "Mn":
            bmp_tbl[cp] = ""
            continue
        decomp = unicodedata.normalize("NFKD", ch)
        parts = []
        for d in decomp:
            if unicodedata.category(d) == "Mn":
                continue
            dl = d.lower()
            parts.append(dl if dl.isalnum() else " ")
        bmp_tbl[cp] = "".join(parts)
    return ascii_tbl, bmp_tbl


_ASCII_TABLE, _BMP_TABLE = _build_norm_tables()


def extract_sentence(line: str) -> str:
    """Uniformly extract sentence text from raw, Leipzig (<id>\\t<sent>), or Tatoeba (<id>\\t<lang>\\t<sent>)."""
    return line.rsplit("\t", 1)[-1].strip()


def exact_key(text: str) -> str:
    s = text.strip()
    return s if s.isascii() else unicodedata.normalize("NFC", s)


def norm_text(text: str) -> str:
    """Lowercase, NFKD diacritics stripped, non-alphanumeric collapsed to single space."""
    if not text:
        return ""
    if text.isascii():
        return " ".join(text.translate(_ASCII_TABLE).split())
    if max(text) < "\u3000":
        return " ".join(text.translate(_BMP_TABLE).split())
    out: list[str] = []
    for ch in unicodedata.normalize("NFKD", text):
        if unicodedata.category(ch) == "Mn":
            continue
        cl = ch.lower()
        out.append(cl if cl.isalnum() else " ")
    return " ".join("".join(out).split())


def text_shingles(norm: str, k: int = SHINGLE_K) -> list[tuple[str, ...]]:
    toks = norm.split()
    if len(toks) < k:
        return []
    return [tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)]


@dataclass(frozen=True)
class EvalEntry:
    lang: str
    idx: int  # 0-based sentence index in corpus
    line_no: int  # 1-based line number in file
    text: str
    exact: str
    norm: str
    shingles: tuple[tuple[str, ...], ...]


@dataclass
class OverlapHit:
    tier: str  # "exact" | "normalized" | "shingle6"
    source_file: str
    source_text: str
    matched_key: str
    eval_refs: list[tuple[str, int, str]]  # (lang, line_no, eval_text)


@dataclass
class DuplicateHit:
    tier: str  # "exact" | "normalized"
    first: tuple[str, int, str]
    duplicate: tuple[str, int, str]


@dataclass
class OverlapReport:
    eval_counts: dict[str, int] = field(default_factory=dict)
    train_files_scanned: int = 0
    train_lines_scanned: int = 0
    train_bytes_scanned: int = 0
    elapsed_s: float = 0.0
    internal_duplicates: list[DuplicateHit] = field(default_factory=list)
    exact_hits: list[OverlapHit] = field(default_factory=list)
    normalized_hits: list[OverlapHit] = field(default_factory=list)
    shingle_hits: list[OverlapHit] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.internal_duplicates or self.exact_hits or self.normalized_hits or self.shingle_hits)


def load_eval_entries(corpus_dir: Path, langs: list[str], shingle_k: int = SHINGLE_K) -> tuple[list[EvalEntry], dict[str, int]]:
    entries: list[EvalEntry] = []
    counts: dict[str, int] = {}
    for lang in langs:
        path = corpus_dir / f"{lang}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"missing eval corpus: {path}")
        sent_idx = 0
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            ex = exact_key(s)
            nt = norm_text(ex)
            sh = tuple(text_shingles(nt, shingle_k))
            entries.append(EvalEntry(lang=lang, idx=sent_idx, line_no=line_no, text=ex, exact=ex, norm=nt, shingles=sh))
            sent_idx += 1
        counts[lang] = sent_idx
    return entries, counts


def find_internal_duplicates(entries: list[EvalEntry]) -> list[DuplicateHit]:
    seen_exact: dict[str, EvalEntry] = {}
    seen_norm: dict[str, EvalEntry] = {}
    dups: list[DuplicateHit] = []
    for e in entries:
        if e.exact in seen_exact:
            prev = seen_exact[e.exact]
            dups.append(DuplicateHit("exact", (prev.lang, prev.line_no, prev.text), (e.lang, e.line_no, e.text)))
        else:
            seen_exact[e.exact] = e
            if e.norm in seen_norm:
                prev = seen_norm[e.norm]
                dups.append(DuplicateHit("normalized", (prev.lang, prev.line_no, prev.text), (e.lang, e.line_no, e.text)))
            else:
                seen_norm[e.norm] = e
    return dups


# Worker-process globals initialized once per pool worker.
_W_EXACT: frozenset[str] = frozenset()
_W_NORM: frozenset[str] = frozenset()
_W_SHINGLES: frozenset[tuple[str, ...]] = frozenset()
_W_W0: frozenset[str] = frozenset()
_W_W01: frozenset[tuple[str, str]] = frozenset()
_W_K: int = SHINGLE_K


def _init_worker(
    exact_set: frozenset[str],
    norm_set: frozenset[str],
    shingle_set: frozenset[tuple[str, ...]],
    w0_set: frozenset[str],
    w01_set: frozenset[tuple[str, str]],
    shingle_k: int,
) -> None:
    global _W_EXACT, _W_NORM, _W_SHINGLES, _W_W0, _W_W01, _W_K
    _W_EXACT = exact_set
    _W_NORM = norm_set
    _W_SHINGLES = shingle_set
    _W_W0 = w0_set
    _W_W01 = w01_set
    _W_K = shingle_k


def _scan_chunk(task: tuple[str, int, int]) -> tuple[int, list[tuple[str, str, str, str]]]:
    """Scan byte range [start, end) of `path`. Returns (lines_scanned, raw_hits)."""
    path_str, start, end = task
    exact_set = _W_EXACT
    norm_set = _W_NORM
    shingle_set = _W_SHINGLES
    w0_set = _W_W0
    w01_set = _W_W01
    k = _W_K
    k_minus_1 = k - 1
    ascii_tbl = _ASCII_TABLE
    bmp_tbl = _BMP_TABLE
    nfc = unicodedata.normalize

    hits: list[tuple[str, str, str, str]] = []
    lines = 0
    with open(path_str, "rb") as f:
        if start > 0:
            f.seek(start)
            f.readline()  # finish partial line handled by preceding chunk
        while f.tell() < end:
            raw = f.readline()
            if not raw:
                break
            lines += 1
            # Fast tab split on raw bytes before decoding if tab present.
            tab = raw.rfind(b"\t")
            payload = raw[tab + 1 :] if tab >= 0 else raw
            text = payload.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            is_asc = text.isascii()
            ex = text if is_asc else nfc("NFC", text)
            if ex in exact_set:
                hits.append(("exact", path_str, ex, ex))
            if is_asc:
                nt = " ".join(text.translate(ascii_tbl).split())
            elif max(text) < "\u3000":
                nt = " ".join(text.translate(bmp_tbl).split())
            else:
                nt = norm_text(text)
            if not nt:
                continue
            if nt in norm_set:
                hits.append(("normalized", path_str, ex, nt))
            if shingle_set:
                toks = nt.split()
                limit = len(toks) - k_minus_1
                if limit > 0:
                    for i in range(limit):
                        w0 = toks[i]
                        if w0 in w0_set and (w0, toks[i + 1]) in w01_set:
                            sh = tuple(toks[i : i + k])
                            if sh in shingle_set:
                                hits.append(("shingle6", path_str, ex, " ".join(sh)))
    return lines, hits


def resolve_train_files(patterns_or_paths: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns_or_paths:
        p = Path(pat)
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
            continue
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix in {".txt", ".tsv"}:
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(child)
            continue
        for match in sorted(glob.glob(pat)):
            mp = Path(match)
            if mp.is_file():
                rp = mp.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(mp)
    return files


def check_overlap(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    langs: list[str] | None = None,
    train_files: list[Path] | None = None,
    *,
    shingle_k: int = SHINGLE_K,
    workers: int | None = None,
    chunk_bytes: int = CHUNK_BYTES,
) -> OverlapReport:
    t0 = time.perf_counter()
    langs = langs if langs is not None else list(DEFAULT_LANGS)
    entries, eval_counts = load_eval_entries(corpus_dir, langs, shingle_k=shingle_k)
    dups = find_internal_duplicates(entries)

    exact_map: dict[str, list[EvalEntry]] = {}
    norm_map: dict[str, list[EvalEntry]] = {}
    shingle_map: dict[str, list[EvalEntry]] = {}
    shingle_tuples: set[tuple[str, ...]] = set()
    for e in entries:
        exact_map.setdefault(e.exact, []).append(e)
        norm_map.setdefault(e.norm, []).append(e)
        for sh in e.shingles:
            shingle_tuples.add(sh)
            shingle_map.setdefault(" ".join(sh), []).append(e)

    exact_set = frozenset(exact_map)
    norm_set = frozenset(norm_map)
    shingle_set = frozenset(shingle_tuples)
    w0_set = frozenset(sh[0] for sh in shingle_set)
    w01_set = frozenset((sh[0], sh[1]) for sh in shingle_set)

    if train_files is None:
        train_files = resolve_train_files(DEFAULT_TRAIN_GLOBS)

    tasks: list[tuple[str, int, int]] = []
    total_bytes = 0
    for fp in train_files:
        size = fp.stat().st_size
        total_bytes += size
        if size == 0:
            continue
        if size <= chunk_bytes:
            tasks.append((str(fp), 0, size))
        else:
            off = 0
            while off < size:
                tasks.append((str(fp), off, min(off + chunk_bytes, size)))
                off += chunk_bytes

    total_lines = 0
    raw_hits: list[tuple[str, str, str, str]] = []
    n_workers = workers if workers is not None else min(os.cpu_count() or 4, max(1, len(tasks)))

    if n_workers <= 1 or len(tasks) <= 1 or total_bytes < 4 * 1024 * 1024:
        _init_worker(exact_set, norm_set, shingle_set, w0_set, w01_set, shingle_k)
        for task in tasks:
            lc, chits = _scan_chunk(task)
            total_lines += lc
            raw_hits.extend(chits)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(exact_set, norm_set, shingle_set, w0_set, w01_set, shingle_k),
        ) as ex:
            for lc, chits in ex.map(_scan_chunk, tasks):
                total_lines += lc
                raw_hits.extend(chits)

    exact_hits: list[OverlapHit] = []
    norm_hits: list[OverlapHit] = []
    shingle_hits: list[OverlapHit] = []
    seen_hit: set[tuple[str, str, str]] = set()
    for tier, src_file, src_text, key in raw_hits:
        dedup_k = (tier, src_file, key)
        if dedup_k in seen_hit:
            continue
        seen_hit.add(dedup_k)
        if tier == "exact":
            refs = [(e.lang, e.line_no, e.text) for e in exact_map[key]]
            exact_hits.append(OverlapHit(tier, src_file, src_text, key, refs))
        elif tier == "normalized":
            refs = [(e.lang, e.line_no, e.text) for e in norm_map[key]]
            norm_hits.append(OverlapHit(tier, src_file, src_text, key, refs))
        else:
            refs = [(e.lang, e.line_no, e.text) for e in shingle_map[key]]
            shingle_hits.append(OverlapHit(tier, src_file, src_text, key, refs))

    return OverlapReport(
        eval_counts=eval_counts,
        train_files_scanned=len(train_files),
        train_lines_scanned=total_lines,
        train_bytes_scanned=total_bytes,
        elapsed_s=round(time.perf_counter() - t0, 2),
        internal_duplicates=dups,
        exact_hits=exact_hits,
        normalized_hits=norm_hits,
        shingle_hits=shingle_hits,
    )


def format_report(rep: OverlapReport, max_show: int = 50) -> str:
    lines = [
        f"Eval corpora: {sum(rep.eval_counts.values())} sentences across {len(rep.eval_counts)} files "
        f"({', '.join(f'{k}={v}' for k, v in rep.eval_counts.items())})",
        f"Scanned: {rep.train_files_scanned} files, {rep.train_lines_scanned:,} lines, "
        f"{rep.train_bytes_scanned / (1024**3):.2f} GiB in {rep.elapsed_s:.2f}s",
        f"Results: internal_dups={len(rep.internal_duplicates)}, exact={len(rep.exact_hits)}, "
        f"normalized={len(rep.normalized_hits)}, shingle6={len(rep.shingle_hits)}",
    ]
    if rep.internal_duplicates:
        lines.append("\nInternal duplicates:")
        for d in rep.internal_duplicates[:max_show]:
            lines.append(
                f"  [{d.tier}] {d.first[0]}:{d.first[1]} == {d.duplicate[0]}:{d.duplicate[1]} :: {d.duplicate[2]!r}"
            )
    for label, bucket in [("Exact overlaps", rep.exact_hits), ("Normalized overlaps", rep.normalized_hits), ("6-word shingle overlaps", rep.shingle_hits)]:
        if bucket:
            lines.append(f"\n{label}:")
            for h in bucket[:max_show]:
                refs = ", ".join(f"{l}:{ln}" for l, ln, _ in h.eval_refs)
                lines.append(f"  [{refs}] key={h.matched_key!r}  in {Path(h.source_file).name}: {h.source_text[:120]!r}")
            if len(bucket) > max_show:
                lines.append(f"  ... and {len(bucket) - max_show} more")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check held-out eval corpora for overlap with training/val corpora.")
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--langs", default=",".join(DEFAULT_LANGS), help="comma-separated eval corpus codes")
    ap.add_argument("--train", action="append", default=None, help="training file/dir/glob (repeatable)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    train_files = resolve_train_files(args.train if args.train else DEFAULT_TRAIN_GLOBS)
    if not train_files:
        print("ERROR: no training/validation files found to check against.", file=sys.stderr)
        return 2

    rep = check_overlap(args.corpus_dir, langs, train_files, workers=args.workers)
    print(format_report(rep))
    return 0 if rep.clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
