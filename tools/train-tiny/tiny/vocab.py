"""Per-language restricted Qwen vocabulary construction and coverage analysis."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .config import (
    EVAL_CORPUS_DIR,
    LEXICON_DIR,
    QWEN_EOS,
    QWEN_VALID,
    SCRATCH_DIR,
    get_lang_prompt,
    load_languages,
    resolve_teacher_dir,
)


def _byte_decoder() -> dict[str, int]:
    """GPT-2 / Qwen byte-level BPE unicode-to-byte table (mirrors lmkconv/tokbin.py)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


def load_token_bytes(teacher_dir: Path | None = None) -> dict[int, bytes]:
    d = teacher_dir or resolve_teacher_dir()
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    dec = _byte_decoder()
    return {int(i): bytes(dec[c] for c in s) for s, i in tj["model"]["vocab"].items() if int(i) < QWEN_VALID}


def build_forced_ids(lang: str, tk: Tokenizer, tb: dict[int, bytes]) -> list[int]:
    """Force-include prompt header tokens, EOS, all 256 single-byte tokens, ASCII, punctuation, & diacritics."""
    forced: list[int] = []
    seen: set[int] = set()

    def add(tid: int) -> None:
        if 0 <= tid < QWEN_VALID and tid not in seen:
            seen.add(tid)
            forced.append(tid)

    # 1. Native prompt header + newline
    prompt = get_lang_prompt(lang)
    for tid in tk.encode(prompt, add_special_tokens=False).ids:
        add(tid)

    # 2. <|endoftext|>
    add(QWEN_EOS)

    # 3. All 256 single-byte tokens (guarantees every UTF-8 byte / ASCII / diacritic fallback is representable)
    for tid, b in sorted(tb.items()):
        if len(b) == 1:
            add(tid)

    # 4. ASCII printable chars (standalone & space-prefixed) + common whitespace/newlines
    for s in ["\n", "\r", "\t", "  ", "\n\n"]:
        for tid in tk.encode(s, add_special_tokens=False).ids:
            add(tid)
    for code in range(32, 127):
        ch = chr(code)
        for variant in (ch, " " + ch):
            ids = tk.encode(variant, add_special_tokens=False).ids
            if len(ids) == 1:
                add(ids[0])

    # 5. Language-specific non-ASCII letters (lower + upper, standalone + space-prefixed)
    langs = load_languages()
    letters = langs.get(lang, {}).get("letters", "")
    for ch in letters:
        for form in {ch, ch.upper()}:
            for variant in (form, " " + form):
                for tid in tk.encode(variant, add_special_tokens=False).ids:
                    add(tid)

    # 6. Common typographic punctuation (curly quotes, em/en dash, ellipsis, guillemets)
    for punct in ["’", "‘", "“", "”", "–", "—", "…", "«", "»", "„", "¿", "¡", "€", "£", "°"]:
        for variant in (punct, " " + punct):
            for tid in tk.encode(variant, add_special_tokens=False).ids:
                add(tid)

    return forced


def build_vocab_map(
    lang: str,
    vocab_size: int,
    token_freq: np.ndarray,
    tk: Tokenizer,
    tb: dict[int, bytes],
) -> dict:
    """Build vocab_map.json dict with exact contract fields."""
    if vocab_size % 8 != 0:
        raise ValueError(f"vocab_size={vocab_size} must be a multiple of 8")
    forced = build_forced_ids(lang, tk, tb)
    n_kept = vocab_size - 1  # last row is OTHER
    if len(forced) >= n_kept:
        raise ValueError(f"Too many forced IDs ({len(forced)}) for vocab_size={vocab_size}")

    forced_set = set(forced)
    # Sort all valid IDs by descending frequency (deterministic tie-break by lower ID)
    order = np.argsort(-token_freq[:QWEN_VALID], kind="stable")
    selected = list(forced)
    for tid in order:
        itid = int(tid)
        if itid not in forced_set:
            selected.append(itid)
            if len(selected) == n_kept:
                break

    assert len(selected) == n_kept
    qwen_ids = selected + [-1]
    other_idx = vocab_size - 1
    eos_student_id = qwen_ids.index(QWEN_EOS)
    return {
        "qwen_ids": qwen_ids,
        "other": other_idx,
        "eos_student_id": eos_student_id,
        "lang": lang,
        "vocab_size": vocab_size,
        "forced_count": len(forced),
        "coverage": {},
    }


def build_qwen_to_student_lut(vmap: dict) -> np.ndarray:
    """Return int32 LUT of length QWEN_VALID mapping Qwen token ID -> student row (or OTHER)."""
    other = int(vmap["other"])
    lut = np.full(QWEN_VALID, other, dtype=np.int32)
    for s_id, q_id in enumerate(vmap["qwen_ids"]):
        if q_id >= 0:
            lut[q_id] = s_id
    return lut


def measure_text_coverage(lines: list[str], tk: Tokenizer, kept_mask: np.ndarray) -> dict[str, float]:
    encs = tk.encode_batch(lines, add_special_tokens=False)
    total = 0
    covered = 0
    seqs_full = 0
    for enc in encs:
        ids = enc.ids
        if not ids:
            continue
        arr = np.asarray(ids, dtype=np.int64)
        arr = np.clip(arr, 0, QWEN_VALID - 1)
        hits = kept_mask[arr]
        c = int(hits.sum())
        total += len(arr)
        covered += c
        if c == len(arr):
            seqs_full += 1
    return {
        "tokens": total,
        "token_cov": round(covered / max(1, total), 6),
        "oov_rate": round(1.0 - covered / max(1, total), 6),
        "full_seq_cov": round(seqs_full / max(1, len(encs)), 6),
    }


def measure_lexicon_coverage(
    lang: str,
    tk: Tokenizer,
    kept_mask: np.ndarray,
    top_k: int = 50_000,
) -> dict[str, float]:
    lex_path = LEXICON_DIR / f"{lang}.tsv.gz"
    if not lex_path.is_file():
        return {}
    rows: list[tuple[str, int]] = []
    with gzip.open(lex_path, "rt", encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].isdigit():
                rows.append((parts[0], int(parts[1])))
    rows.sort(key=lambda r: -r[1])

    def eval_subset(subset: list[tuple[str, int]]) -> dict[str, float]:
        words = [w for w, _ in subset]
        freqs = np.asarray([c for _, c in subset], dtype=np.float64)
        total_freq = float(freqs.sum())

        def check_variants(variants: list[str]) -> tuple[float, float]:
            encs = tk.encode_batch(variants, add_special_tokens=False)
            ok = np.zeros(len(variants), dtype=bool)
            for idx, enc in enumerate(encs):
                if enc.ids and all(kept_mask[min(t, QWEN_VALID - 1)] for t in enc.ids):
                    ok[idx] = True
            return float(ok.mean()), float(freqs[ok].sum() / max(1.0, total_freq))

        bare_u, bare_w = check_variants(words)
        sp_u, sp_w = check_variants([" " + w for w in words])
        cap_words = [w[:1].upper() + w[1:] for w in words]
        cap_sp_u, cap_sp_w = check_variants([" " + w for w in cap_words])

        # Also check "all 4 variants" (w, " "+w, W, " "+W) — matches lmk-search PathIndex
        encs_all = [
            tk.encode_batch(words, add_special_tokens=False),
            tk.encode_batch([" " + w for w in words], add_special_tokens=False),
            tk.encode_batch(cap_words, add_special_tokens=False),
            tk.encode_batch([" " + w for w in cap_words], add_special_tokens=False),
        ]
        both_ok = np.ones(len(words), dtype=bool)
        all4_ok = np.ones(len(words), dtype=bool)
        for v_idx, encs in enumerate(encs_all):
            for i, enc in enumerate(encs):
                if not enc.ids or not all(kept_mask[min(t, QWEN_VALID - 1)] for t in enc.ids):
                    all4_ok[i] = False
                    if v_idx < 2:
                        both_ok[i] = False
        return {
            "n_words": len(words),
            "bare_unweighted": round(bare_u, 5),
            "bare_freq_weighted": round(bare_w, 5),
            "space_unweighted": round(sp_u, 5),
            "space_freq_weighted": round(sp_w, 5),
            "both_bare_and_space_unweighted": round(float(both_ok.mean()), 5),
            "both_bare_and_space_freq_weighted": round(float(freqs[both_ok].sum() / max(1.0, total_freq)), 5),
            "title_space_unweighted": round(cap_sp_u, 5),
            "all4_unweighted": round(float(all4_ok.mean()), 5),
            "all4_freq_weighted": round(float(freqs[all4_ok].sum() / max(1.0, total_freq)), 5),
        }

    return {
        f"top{top_k // 1000}k": eval_subset(rows[:top_k]),
        "full": eval_subset(rows),
    }


def analyze_vocab_sizes(
    lang: str,
    sizes: list[int],
    data_root: Path | None = None,
    out_root: Path | None = None,
) -> dict:
    data_dir = (data_root or (SCRATCH_DIR / "data")) / lang
    out_dir = (out_root or (SCRATCH_DIR / "vocab")) / lang
    out_dir.mkdir(parents=True, exist_ok=True)

    freq = np.load(data_dir / "token_freq_weighted.npy")
    teacher_dir = resolve_teacher_dir()
    tk = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    tb = load_token_bytes(teacher_dir)

    val_kb = [
        ln for ln in (data_dir / "val" / "keyboard_val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    val_os = [
        ln
        for ln in (data_dir / "val" / "opensubtitles.txt").read_text(encoding="utf-8").splitlines()[:5000]
        if ln.strip()
    ]
    val_tat = [ln for ln in (data_dir / "val" / "tatoeba.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_news = [
        ln
        for ln in (data_dir / "val" / "leipzig_news.txt").read_text(encoding="utf-8").splitlines()[:2000]
        if ln.strip()
    ]
    val_wiki = [
        ln
        for ln in (data_dir / "val" / "leipzig_wiki.txt").read_text(encoding="utf-8").splitlines()[:2000]
        if ln.strip()
    ]

    eval_path = EVAL_CORPUS_DIR / f"{lang}.txt"
    eval_lines = []
    if eval_path.is_file():
        eval_lines = [
            ln.strip()
            for ln in eval_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]

    report: dict[str, dict] = {}
    for v in sizes:
        vmap = build_vocab_map(lang, v, freq, tk, tb)
        kept_mask = np.zeros(QWEN_VALID, dtype=bool)
        for qid in vmap["qwen_ids"]:
            if qid >= 0:
                kept_mask[qid] = True

        cov = {
            "val_keyboard": measure_text_coverage(val_kb, tk, kept_mask),
            "val_opensubtitles": measure_text_coverage(val_os, tk, kept_mask),
            "val_tatoeba": measure_text_coverage(val_tat, tk, kept_mask),
            "val_news": measure_text_coverage(val_news, tk, kept_mask),
            "val_wiki": measure_text_coverage(val_wiki, tk, kept_mask),
            "eval_corpus": measure_text_coverage(eval_lines, tk, kept_mask) if eval_lines else {},
            "lexicon": measure_lexicon_coverage(lang, tk, kept_mask, top_k=50_000),
        }
        vmap["coverage"] = cov
        (out_dir / f"vocab_{v}.json").write_text(json.dumps(vmap, indent=2) + "\n", encoding="utf-8")
        report[str(v)] = {
            "vocab_size": v,
            "forced_count": vmap["forced_count"],
            "val_kb_tok_cov": cov["val_keyboard"]["token_cov"],
            "val_os_tok_cov": cov["val_opensubtitles"]["token_cov"],
            "val_tat_tok_cov": cov["val_tatoeba"]["token_cov"],
            "val_news_tok_cov": cov["val_news"]["token_cov"],
            "eval_corpus_tok_cov": cov["eval_corpus"].get("token_cov"),
            "lex50k_space_u": cov["lexicon"].get("top50k", {}).get("space_unweighted"),
            "lex50k_space_w": cov["lexicon"].get("top50k", {}).get("space_freq_weighted"),
            "lex50k_both_u": cov["lexicon"].get("top50k", {}).get("both_bare_and_space_unweighted"),
            "lex50k_both_w": cov["lexicon"].get("top50k", {}).get("both_bare_and_space_freq_weighted"),
            "lexfull_space_u": cov["lexicon"].get("full", {}).get("space_unweighted"),
            "lexfull_both_u": cov["lexicon"].get("full", {}).get("both_bare_and_space_unweighted"),
            "lexfull_both_w": cov["lexicon"].get("full", {}).get("both_bare_and_space_freq_weighted"),
        }
        r = report[str(v)]
        print(
            f"[{lang} V={v:5d}] val_kb={r['val_kb_tok_cov']:.4f} eval={r['eval_corpus_tok_cov']:.4f} "
            f"lex50k(sp/both u)={r['lex50k_space_u']:.4f}/{r['lex50k_both_u']:.4f} "
            f"lex50k(both w)={r['lex50k_both_w']:.4f} "
            f"lexFull(both u/w)={r['lexfull_both_u']:.4f}/{r['lexfull_both_w']:.4f}",
            flush=True,
        )

    (out_dir / "coverage_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build per-language vocab maps and coverage tables")
    ap.add_argument("--langs", default="en,ro,es")
    ap.add_argument("--sizes", default="8192,12288,16384")
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    for lang in [x.strip() for x in args.langs.split(",") if x.strip()]:
        analyze_vocab_sizes(lang, sizes)


if __name__ == "__main__":
    main()
