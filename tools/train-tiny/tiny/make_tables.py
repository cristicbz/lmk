"""Generate verified Markdown summary tables from build/ and build/td-models/ JSONs."""

from __future__ import annotations

import json
from pathlib import Path

from .config import SCRATCH_DIR, TD_MODELS_DIR


def print_data_and_vocab_tables(langs: list[str]) -> None:
    print("## Data Sources & Token Counts")
    print("| Lang | Source | Domain | Train Lines | Val Lines | Train Tokens | Weight | Licence |")
    print("|---|---|---|---:|---:|---:|---:|---|")
    for lang in langs:
        mp = SCRATCH_DIR / "data" / lang / "manifest.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        w = m["domain_weights"]
        for s in m["sources"]:
            print(
                f"| {lang} | {s['name']} | {s['domain']} | {s['train_lines']:,} | {s['val_lines']:,} | "
                f"{s['train_tokens']:,} | {w.get(s['name'], 0):.0%} | {s['licence']} |"
            )
        print(f"| **{lang}** | **TOTAL** | – | – | – | **{m['total_train_tokens']:,}** | **100%** | – |")

    print("\n## Vocabulary Coverage (8192 / 12288 / 16384)")
    print(
        "| Lang | V | Forced | val_kb tok cov | eval tok cov | lex50k space (unw / freq-w) | "
        "lex50k bare (unw / freq-w) | lex50k both (unw / freq-w) | lexFull space (unw / freq-w) |"
    )
    print("|---|---:|---:|---:|---:|---|---|---|---|")
    for lang in langs:
        for v in (8192, 12288, 16384):
            vp = SCRATCH_DIR / "vocab" / lang / f"vocab_{v}.json"
            if not vp.is_file():
                continue
            d = json.loads(vp.read_text(encoding="utf-8"))
            c = d["coverage"]
            l50 = c["lexicon"]["top50k"]
            lf = c["lexicon"]["full"]
            ec = c.get("eval_corpus", {}).get("token_cov")
            ec_s = f"{ec * 100:.2f}%" if ec is not None else "–"
            bu, bw = l50["both_bare_and_space_unweighted"] * 100, l50["both_bare_and_space_freq_weighted"] * 100
            print(
                f"| {lang} | {v:,} | {d['forced_count']} | {c['val_keyboard']['token_cov'] * 100:.2f}% | {ec_s} | "
                f"{l50['space_unweighted'] * 100:.1f}% / {l50['space_freq_weighted'] * 100:.2f}% | "
                f"{l50['bare_unweighted'] * 100:.1f}% / {l50['bare_freq_weighted'] * 100:.2f}% | "
                f"{bu:.1f}% / {bw:.2f}% | "
                f"{lf['space_unweighted'] * 100:.1f}% / {lf['space_freq_weighted'] * 100:.2f}% |"
            )


def print_exported_models_table(models_root: Path = TD_MODELS_DIR) -> None:
    print("\n## Exported Models Summary")
    print(
        "| Model | Lang | V | Params | Tokens | Elapsed | Avg tok/s | Peak VRAM | "
        "Final val KL | Final val PPL | Top-1 / Top-3 agree |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for d in sorted(models_root.iterdir()):
        tj = d / "train.json"
        if not d.is_dir() or not tj.is_file() or d.name.startswith("."):
            continue
        m = json.loads(tj.read_text(encoding="utf-8"))
        fv = m.get("final_val", {})
        el_m = m.get("elapsed_s", 0) / 60.0
        print(
            f"| {d.name} | {m['lang']} | {m['vocab_size']:,} | {m['params'] / 1e6:.2f}M | "
            f"{m['tokens_seen'] / 1e6:.1f}M | {el_m:.1f}m | {m['avg_tokens_per_sec'] / 1e3:.1f}k | "
            f"{m['peak_vram_gb']:.2f} GB | {fv.get('val_kl', 0):.4f} | {fv.get('val_ppl', 0):.2f} | "
            f"{fv.get('val_top1_agree', 0) * 100:.2f}% / {fv.get('val_top3_agree', 0) * 100:.2f}% |"
        )


def print_eval_tables(eval_path: Path) -> None:
    if not eval_path.is_file():
        return
    data = json.loads(eval_path.read_text(encoding="utf-8"))

    for split, label in (("val_keyboard", "Held-out Keyboard Text"), ("eval_corpus", "eval/corpus/<lang>.txt")):
        print(f"\n## Size vs Quality — {label} (f32)")
        print(
            "| Lang | Model | Params | f32 MB | Q8 MB | Q4 MB | PPL_V | BPB_V | KL vs T | "
            "Tok T1/T3 agree | Word T1/T3 | Word T1/T3 (ci) |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for _gkey, g in sorted(data.get("groups", {}).items()):
            lang = g["lang"]
            u = g["unigram"].get(split)
            t = g["teacher"].get(split)
            if u:
                print(
                    f"| {lang} | unigram baseline | – | – | – | – | {u['ppl_v']:.2f} | {u['bpb_v']:.4f} | – | "
                    f"– | {u['word_top1'] * 100:.1f}% / {u['word_top3'] * 100:.1f}% | "
                    f"{u['word_top1_ci'] * 100:.1f}% / {u['word_top3_ci'] * 100:.1f}% |"
                )
            if t:
                ppl_s = f"{t['ppl_v']:.2f} (full {t.get('ppl_full', 0):.2f})"
                bpb_s = f"{t['bpb_v']:.4f} ({t.get('bpb_full', 0):.4f})"
                print(
                    f"| {lang} | **teacher (0.6B bf16)** | 596M | 1137 | – | – | {ppl_s} | {bpb_s} | 0.0000 | "
                    f"100% / 100% | {t['word_top1'] * 100:.1f}% / {t['word_top3'] * 100:.1f}% | "
                    f"{t['word_top1_ci'] * 100:.1f}% / {t['word_top3_ci'] * 100:.1f}% |"
                )
            for mname, m in sorted(data.get("models", {}).items()):
                if m["lang"] != lang or m["vocab_size"] != g["vocab_size"]:
                    continue
                r_f32 = m["recipes"].get("f32")
                if not r_f32 or split not in r_f32:
                    continue
                s = r_f32[split]
                mb_f32 = r_f32["packed_mb"]
                mb_q8 = m["recipes"].get("q8_rows_a8", {}).get("packed_mb", 0.0)
                mb_q4 = m["recipes"].get("q4_g32_rtn_a8", {}).get("packed_mb", 0.0)
                mb_q4_s = f"{mb_q4:.2f}" if mb_q4 else "–"
                print(
                    f"| {lang} | {mname} | {m['params'] / 1e6:.2f}M | {mb_f32:.2f} | {mb_q8:.2f} | {mb_q4_s} | "
                    f"{s['ppl_v']:.2f} | {s['bpb_v']:.4f} | {s['kl_to_teacher']:.4f} | "
                    f"{s['top1_agree_teacher'] * 100:.1f}% / {s['top3_agree_teacher'] * 100:.1f}% | "
                    f"{s['word_top1'] * 100:.1f}% / {s['word_top3'] * 100:.1f}% | "
                    f"{s['word_top1_ci'] * 100:.1f}% / {s['word_top3_ci'] * 100:.1f}% |"
                )

    print("\n## Simulated Quantisation Ablation")
    print(
        "| Model | Recipe | Packed MB | val KL | val PPL | val Tok T1/T3 | val Word T1/T3 | "
        "eval PPL | eval Word T1/T3 |"
    )
    print("|---|---|---:|---:|---:|---|---|---:|---|")
    for mname, m in sorted(data.get("models", {}).items()):
        if len(m.get("recipes", {})) <= 3:
            continue
        for rname, r in m["recipes"].items():
            vk = r.get("val_keyboard", {})
            ec = r.get("eval_corpus", {})
            ec_ppl = f"{ec['ppl_v']:.2f}" if ec else "–"
            ec_w = f"{ec['word_top1'] * 100:.1f}% / {ec['word_top3'] * 100:.1f}%" if ec else "–"
            print(
                f"| {mname} | `{rname}` | {r['packed_mb']:.2f} | {vk.get('kl_to_teacher', 0):.4f} | "
                f"{vk.get('ppl_v', 0):.2f} | {vk.get('top1_agree_teacher', 0) * 100:.1f}% / "
                f"{vk.get('top3_agree_teacher', 0) * 100:.1f}% | {vk.get('word_top1', 0) * 100:.1f}% / "
                f"{vk.get('word_top3', 0) * 100:.1f}% | {ec_ppl} | {ec_w} |"
            )


def main() -> None:
    langs = [p.name for p in sorted((SCRATCH_DIR / "data").iterdir()) if p.is_dir()]
    print_data_and_vocab_tables(langs)
    if TD_MODELS_DIR.is_dir():
        print_exported_models_table(TD_MODELS_DIR)
    print_eval_tables(SCRATCH_DIR / "eval" / "full_eval.json")


if __name__ == "__main__":
    main()
