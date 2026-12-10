"""Corpus loading, cleaning, disjoint train/val splitting, and binary pre-tokenization."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import regex
from tokenizers import Tokenizer

from .config import (
    NG_SRC_DIR,
    QWEN_VALID,
    SCRATCH_DIR,
    get_lang_prompt,
    resolve_teacher_dir,
)

LETTER_RE = regex.compile(r"\p{L}")
HTML_TAG_RE = regex.compile(r"</?[a-zA-Z][^>]*>")
MULTI_SPACE_RE = regex.compile(r"\s+")
SUB_LEAD_RE = regex.compile(r"^(?:[-–—]+\s*|[♪♫#]+\s*)+")
RO_CEDILLA_TABLE = str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"})


@dataclass(frozen=True)
class SourceSpec:
    name: str
    domain: str  # "subtitles" | "tatoeba" | "news" | "wiki"
    path: Path
    fmt: str  # "lines" | "tatoeba_tsv" | "leipzig_tsv"
    licence: str
    citation: str


def get_sources(lang: str) -> list[SourceSpec]:
    leipzig_map: dict[str, tuple[str, str]] = {
        "en": ("eng_news_2025_1M-sentences.txt", "eng_wikipedia_2016_1M-sentences.txt"),
        "ro": ("ron_news_2024_1M-sentences.txt", "ron_wikipedia_2021_1M-sentences.txt"),
        "es": ("spa_news_2024_1M-sentences.txt", "spa_wikipedia_2021_1M-sentences.txt"),
        "fr": ("fra_news_2024_1M-sentences.txt", "fra_wikipedia_2021_1M-sentences.txt"),
        "de": ("deu_news_2025_1M-sentences.txt", "deu_wikipedia_2021_1M-sentences.txt"),
        "pt": ("por-pt_web_2015_1M-sentences.txt", "por_wikipedia_2021_1M-sentences.txt"),
        "it": ("ita_news_2024_1M-sentences.txt", "ita_wikipedia_2021_1M-sentences.txt"),
    }
    tatoeba_map = {
        "en": "eng.tsv",
        "ro": "ron.tsv",
        "es": "spa.tsv",
        "fr": "fra.tsv",
        "de": "deu.tsv",
        "pt": "por.tsv",
        "it": "ita.tsv",
    }
    if lang not in leipzig_map:
        raise ValueError(f"Unsupported language for the corpora directory (build/ng-src): {lang}")

    news_file, wiki_file = leipzig_map[lang]
    return [
        SourceSpec(
            name="opensubtitles",
            domain="subtitles",
            path=NG_SRC_DIR / "os" / f"{lang}.txt",
            fmt="lines",
            licence="CC BY-SA 4.0 (OPUS OpenSubtitles 2018)",
            citation="Lison, Tiedemann & Kouylekov (LREC 2018)",
        ),
        SourceSpec(
            name="tatoeba",
            domain="tatoeba",
            path=NG_SRC_DIR / "tatoeba" / tatoeba_map[lang],
            fmt="tatoeba_tsv",
            licence="CC BY 2.0 FR (Tatoeba)",
            citation="tatoeba.org",
        ),
        SourceSpec(
            name="leipzig_news",
            domain="news",
            path=NG_SRC_DIR / "leipzig" / news_file,
            fmt="leipzig_tsv",
            licence="CC BY 4.0 (Leipzig Corpora Collection)",
            citation="Goldhahn, Eckart & Quasthoff (LREC 2012)",
        ),
        SourceSpec(
            name="leipzig_wiki",
            domain="wiki",
            path=NG_SRC_DIR / "leipzig" / wiki_file,
            fmt="leipzig_tsv",
            licence="CC BY 4.0 / CC BY-SA (Leipzig Wikipedia)",
            citation="Goldhahn, Eckart & Quasthoff (LREC 2012)",
        ),
    ]


def clean_line(raw: str, lang: str, domain: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    if domain == "subtitles":
        if "<" in s:
            s = HTML_TAG_RE.sub("", s)
        s = SUB_LEAD_RE.sub("", s).strip()
        s = s.replace("♪", "").replace("♫", "").strip()
    s = MULTI_SPACE_RE.sub(" ", s)
    if not s or len(s) > 600:
        return None
    s = unicodedata.normalize("NFC", s)
    if lang == "ro":
        s = s.translate(RO_CEDILLA_TABLE)
    if not LETTER_RE.search(s):
        return None
    return s


def iter_source_lines(spec: SourceSpec, lang: str):
    with spec.path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            if spec.fmt == "tatoeba_tsv":
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    continue
                text = parts[2]
            elif spec.fmt == "leipzig_tsv":
                parts = raw.rstrip("\r\n").split("\t", 1)
                if len(parts) < 2:
                    continue
                text = parts[1]
            else:
                text = raw
            cleaned = clean_line(text, lang, spec.domain)
            if cleaned is not None:
                yield cleaned


def load_tokenizer(teacher_dir: Path | None = None) -> Tokenizer:
    d = teacher_dir or resolve_teacher_dir()
    tk = Tokenizer.from_file(str(d / "tokenizer.json"))
    return tk


def _encode_paragraphs(
    tk: Tokenizer,
    paragraphs: list[str],
    out_tokens_f,
    starts: list[int],
    token_cursor: int,
    token_counts: np.ndarray,
) -> int:
    encs = tk.encode_batch(paragraphs, add_special_tokens=False)
    buf: list[int] = []
    for enc in encs:
        ids = enc.ids
        if not ids:
            continue
        starts.append(token_cursor + len(buf))
        buf.extend(ids)
    if buf:
        arr = np.asarray(buf, dtype=np.uint32)
        if int(arr.max()) >= QWEN_VALID:
            arr = np.clip(arr, 0, QWEN_VALID - 1)
        arr.tofile(out_tokens_f)
        token_counts += np.bincount(arr, minlength=QWEN_VALID)
        token_cursor += len(arr)
    return token_cursor


def _prepare_subtitles(
    spec: SourceSpec,
    lang: str,
    tk: Tokenizer,
    out_dir: Path,
    val_lines: int = 20_000,
    lines_per_para: int = 24,
    batch_paras: int = 4096,
    seed: int = 42,
) -> tuple[dict, np.ndarray, list[str]]:
    """Stream OpenSubtitles, hold out tail `val_lines` (disjoint movies), tokenize train paragraphs."""
    # First count total valid lines or use ring buffer for last val_lines so we only read once!
    from collections import deque

    rng = random.Random(seed)
    ring: deque[str] = deque()
    train_para_buf: list[str] = []
    cur_lines: list[str] = []
    starts: list[int] = []
    token_counts = np.zeros(QWEN_VALID, dtype=np.int64)
    token_cursor = 0
    n_train_lines = 0

    bin_path = out_dir / f"{spec.name}_train.bin"
    starts_path = out_dir / f"{spec.name}_train.starts.bin"

    def flush_cur():
        nonlocal cur_lines
        if not cur_lines:
            return
        # Join consecutive subtitle lines from the same film mostly with space, 20% newline
        parts = [cur_lines[0]]
        for ln in cur_lines[1:]:
            sep = "\n" if rng.random() < 0.20 else " "
            parts.append(sep + ln)
        # Trailing newline separates independent movie blocks
        train_para_buf.append("".join(parts) + "\n")
        cur_lines = []

    with bin_path.open("wb") as out_f:
        for line in iter_source_lines(spec, lang):
            ring.append(line)
            if len(ring) > val_lines:
                oldest = ring.popleft()
                n_train_lines += 1
                cur_lines.append(oldest)
                if len(cur_lines) >= lines_per_para:
                    flush_cur()
                    if len(train_para_buf) >= batch_paras:
                        token_cursor = _encode_paragraphs(tk, train_para_buf, out_f, starts, token_cursor, token_counts)
                        train_para_buf.clear()
        flush_cur()
        if train_para_buf:
            token_cursor = _encode_paragraphs(tk, train_para_buf, out_f, starts, token_cursor, token_counts)
            train_para_buf.clear()

    np.asarray(starts, dtype=np.uint64).tofile(starts_path)
    val_list = list(ring)
    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in asdict(spec).items()},
        "train_lines": n_train_lines,
        "val_lines": len(val_list),
        "train_tokens": token_cursor,
        "num_starts": len(starts),
        "split_rule": f"tail {val_lines} lines held out (disjoint movies)",
    }
    return meta, token_counts, val_list


def _prepare_sentence_corpus(
    spec: SourceSpec,
    lang: str,
    tk: Tokenizer,
    out_dir: Path,
    val_target: int = 5_000,
    lines_per_para: int = 16,
    batch_paras: int = 4096,
    seed: int = 42,
) -> tuple[dict, np.ndarray, list[str]]:
    """Load sentence corpus (Leipzig or Tatoeba), deterministic stride val split, shuffle train, tokenize."""
    lines = list(iter_source_lines(spec, lang))
    total = len(lines)
    stride = max(20, total // val_target) if total > val_target * 2 else max(10, total // max(1, val_target // 2))
    val_list: list[str] = []
    train_lines: list[str] = []
    for idx, ln in enumerate(lines):
        if idx % stride == 0 and len(val_list) < val_target:
            val_list.append(ln)
        else:
            train_lines.append(ln)

    rng = random.Random(seed)
    rng.shuffle(train_lines)

    starts: list[int] = []
    token_counts = np.zeros(QWEN_VALID, dtype=np.int64)
    token_cursor = 0
    bin_path = out_dir / f"{spec.name}_train.bin"
    starts_path = out_dir / f"{spec.name}_train.starts.bin"

    with bin_path.open("wb") as out_f:
        para_buf: list[str] = []
        for i in range(0, len(train_lines), lines_per_para):
            chunk = train_lines[i : i + lines_per_para]
            # Join independent sentences with newline so each line is a fresh sentence
            para_buf.append("\n".join(chunk) + "\n")
            if len(para_buf) >= batch_paras:
                token_cursor = _encode_paragraphs(tk, para_buf, out_f, starts, token_cursor, token_counts)
                para_buf.clear()
        if para_buf:
            token_cursor = _encode_paragraphs(tk, para_buf, out_f, starts, token_cursor, token_counts)
            para_buf.clear()

    np.asarray(starts, dtype=np.uint64).tofile(starts_path)
    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in asdict(spec).items()},
        "train_lines": len(train_lines),
        "val_lines": len(val_list),
        "train_tokens": token_cursor,
        "num_starts": len(starts),
        "split_rule": f"deterministic stride idx % {stride} == 0 (max {val_target}) held out",
    }
    return meta, token_counts, val_list


def default_domain_weights(sources_meta: list[dict]) -> dict[str, float]:
    """~75% keyboard-register (OpenSubtitles + Tatoeba), ~25% edited (news + wiki).

    When Tatoeba is small (<3M tokens, e.g. ro), shift weight from Tatoeba to OpenSubtitles
    so Tatoeba isn't heavily over-repeated.
    """
    by_name = {m["name"]: m["train_tokens"] for m in sources_meta}
    tat_toks = by_name.get("tatoeba", 0)
    if tat_toks < 3_000_000:
        return {"opensubtitles": 0.65, "tatoeba": 0.10, "leipzig_news": 0.15, "leipzig_wiki": 0.10}
    return {"opensubtitles": 0.55, "tatoeba": 0.20, "leipzig_news": 0.15, "leipzig_wiki": 0.10}


def prepare_language(
    lang: str,
    out_root: Path | None = None,
    force: bool = False,
    ray_threads: int = 8,
) -> Path:
    """Prepare pre-tokenized binary train corpora, held-out val files, and token frequency counts."""
    os.environ.setdefault("RAYON_NUM_THREADS", str(ray_threads))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    out_dir = (out_root or (SCRATCH_DIR / "data")) / lang
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    tk = load_tokenizer()
    prompt_text = get_lang_prompt(lang)
    prompt_ids = tk.encode(prompt_text, add_special_tokens=False).ids

    specs = get_sources(lang)
    sources_meta: list[dict] = []
    counts_by_source: dict[str, np.ndarray] = {}
    val_by_source: dict[str, list[str]] = {}

    t0 = time.time()
    for spec in specs:
        ts = time.time()
        if spec.domain == "subtitles":
            meta, counts, val_lines = _prepare_subtitles(spec, lang, tk, out_dir)
        else:
            val_target = 3_000 if spec.domain == "tatoeba" else 5_000
            meta, counts, val_lines = _prepare_sentence_corpus(spec, lang, tk, out_dir, val_target=val_target)
        sources_meta.append(meta)
        counts_by_source[spec.name] = counts
        val_by_source[spec.name] = val_lines
        print(
            f"[{lang}] {spec.name}: {meta['train_tokens']:,} train tok "
            f"({meta['train_lines']:,} train / {meta['val_lines']:,} val lines) in {time.time() - ts:.1f}s",
            flush=True,
        )

    weights = default_domain_weights(sources_meta)
    # Save raw and domain-weighted token counts for vocab construction
    total_counts = np.zeros(QWEN_VALID, dtype=np.int64)
    weighted_freq = np.zeros(QWEN_VALID, dtype=np.float64)
    for m in sources_meta:
        name = m["name"]
        c = counts_by_source[name]
        total_counts += c
        s = float(c.sum())
        if s > 0:
            weighted_freq += weights.get(name, 0.0) * (c.astype(np.float64) / s)

    np.save(out_dir / "token_counts_raw.npy", total_counts)
    np.save(out_dir / "token_freq_weighted.npy", weighted_freq)

    # Save held-out validation splits:
    # 1) val_keyboard.txt: 2000 Tatoeba + 2000 OpenSubtitles (grouped 4-line convos + single sentences)
    # 2) val_by_source.json: raw held-out lines per source for domain-level eval
    val_dir = out_dir / "val"
    val_dir.mkdir(exist_ok=True)
    for name, lines in val_by_source.items():
        (val_dir / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build balanced held-out keyboard-register eval blocks (sentences & short multi-sentence msgs)
    rng = random.Random(12345)
    os_val = val_by_source["opensubtitles"]
    tat_val = val_by_source["tatoeba"]
    kb_samples: list[str] = []
    # 500 4-line subtitle conversations (multi-sentence context)
    for i in range(0, min(len(os_val) - 4, 2000), 4):
        kb_samples.append(" ".join(os_val[i : i + 4]))
    # 500 single subtitle utterances
    for i in range(2000, min(len(os_val), 2500)):
        kb_samples.append(os_val[i])
    # 500 Tatoeba everyday sentences
    tat_copy = list(tat_val)
    rng.shuffle(tat_copy)
    kb_samples.extend(tat_copy[:500])
    (val_dir / "keyboard_val.txt").write_text("\n".join(kb_samples) + "\n", encoding="utf-8")

    manifest = {
        "lang": lang,
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "total_train_tokens": int(total_counts.sum()),
        "domain_weights": weights,
        "sources": sources_meta,
        "elapsed_s": round(time.time() - t0, 1),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{lang}] Prepared total {manifest['total_train_tokens']:,} train tokens in {manifest['elapsed_s']}s",
        flush=True,
    )
    return out_dir


class MixedTokenDataset:
    """Fast memmap-backed mixed-domain sampler prepending the language prompt header to every sequence."""

    def __init__(
        self,
        data_dir: Path,
        seq_len: int = 192,
        fresh_start_prob: float = 0.75,
        seed: int = 1337,
        weights_override: dict[str, float] | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.prompt_ids = np.asarray(self.manifest["prompt_ids"], dtype=np.int64)
        self.prompt_len = len(self.prompt_ids)
        self.seq_len = seq_len
        self.body_len = seq_len - self.prompt_len
        if self.body_len < 16:
            raise ValueError(f"seq_len={seq_len} too small for prompt_len={self.prompt_len}")
        self.fresh_start_prob = fresh_start_prob
        self.rng = np.random.default_rng(seed)

        weights_map = weights_override or self.manifest["domain_weights"]
        self.names: list[str] = []
        self.probs: list[float] = []
        self.tokens: list[np.memmap] = []
        self.starts: list[np.memmap] = []
        self.valid_starts_len: list[int] = []

        for src in self.manifest["sources"]:
            name = src["name"]
            w = float(weights_map.get(name, 0.0))
            if w <= 0:
                continue
            tok = np.memmap(data_dir / f"{name}_train.bin", dtype=np.uint32, mode="r")
            st = np.memmap(data_dir / f"{name}_train.starts.bin", dtype=np.uint64, mode="r")
            if len(tok) <= self.body_len + 1:
                continue
            max_pos = len(tok) - self.body_len
            valid_n = int(np.searchsorted(st, max_pos, side="right"))
            self.names.append(name)
            self.probs.append(w)
            self.tokens.append(tok)
            self.starts.append(st)
            self.valid_starts_len.append(max(1, valid_n))

        p = np.asarray(self.probs, dtype=np.float64)
        self.probs_arr = p / p.sum()

    def sample_batch(self, batch_size: int) -> np.ndarray:
        """Return int64 array of shape [batch_size, seq_len] in Qwen token IDs."""
        batch = np.empty((batch_size, self.seq_len), dtype=np.int64)
        batch[:, : self.prompt_len] = self.prompt_ids[None, :]
        src_choices = self.rng.choice(len(self.names), size=batch_size, p=self.probs_arr)
        fresh_flags = self.rng.random(batch_size) < self.fresh_start_prob
        for i in range(batch_size):
            si = int(src_choices[i])
            tok = self.tokens[si]
            max_pos = len(tok) - self.body_len
            if fresh_flags[i]:
                st = self.starts[si]
                idx = int(self.rng.integers(0, self.valid_starts_len[si]))
                pos = int(st[idx])
                if pos > max_pos:
                    pos = max_pos
            else:
                pos = int(self.rng.integers(0, max_pos + 1))
            batch[i, self.prompt_len :] = tok[pos : pos + self.body_len]
        return batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare pre-tokenized corpora for lmk-tiny")
    ap.add_argument("--langs", default="en,ro,es", help="Comma-separated language codes")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    for lang in [x.strip() for x in args.langs.split(",") if x.strip()]:
        prepare_language(lang, force=args.force, ray_threads=args.threads)


if __name__ == "__main__":
    main()
