"""Fast batched Phase-3 evaluator: loads teacher once, evaluates all exported models + quant ablation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .config import EVAL_CORPUS_DIR, QWEN_VALID, SCRATCH_DIR, TD_MODELS_DIR, resolve_teacher_dir
from .eval_metrics import (
    VocabClassifier,
    _make_last_lp_fn,
    eval_next_word_accuracy,
    eval_token_metrics,
    eval_unigram_baseline,
)
from .fast_teacher import FusedQwen3Teacher
from .model import load_student, load_teacher
from .quant_sim import STANDARD_RECIPES, SimQuantDecoder, estimate_packed_bytes
from .vocab import build_qwen_to_student_lut, load_token_bytes


def _update_train_json(model_dir: Path, payload: dict) -> None:
    tj_path = model_dir / "train.json"
    if not tj_path.is_file():
        return
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    tj["eval_metrics"] = payload
    tmp = model_dir / ".train.json.tmp"
    tmp.write_text(json.dumps(tj, indent=2) + "\n", encoding="utf-8")
    tmp.rename(tj_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-evaluate exported tiny models + quantisation ablation")
    ap.add_argument("--models", required=True, help="Comma-separated model dir names under build/td-models/")
    ap.add_argument(
        "--quant-models",
        default="",
        help="Comma-separated subset of models to run full 8-recipe quant ablation on (default: all 10m models)",
    )
    ap.add_argument("--max-val-lines", type=int, default=250)
    ap.add_argument("--max-word-cases", type=int, default=400)
    ap.add_argument("--out", type=Path, default=SCRATCH_DIR / "eval" / "full_eval.json")
    ap.add_argument("--merge", action="store_true", help="Merge into existing --out JSON instead of overwriting")
    ap.add_argument("--update-train-json", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    if args.quant_models:
        quant_set = {x.strip() for x in args.quant_models.split(",") if x.strip()}
    else:
        quant_set = {m for m in model_names if "-10m" in m and "-pilot" not in m}

    t0 = time.time()
    teacher_dir = resolve_teacher_dir()
    tk = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    tb = load_token_bytes(teacher_dir)
    raw_teacher = load_teacher(device=device, dtype=torch.bfloat16, teacher_dir=teacher_dir)
    teacher = FusedQwen3Teacher(raw_teacher)
    del raw_teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vc_full = VocabClassifier(list(range(QWEN_VALID)), tb, other_idx=None)

    def teacher_last_lp(x: torch.Tensor, last_pos: torch.Tensor) -> torch.Tensor:
        h = teacher.hidden(x)
        h_last = h[torch.arange(x.shape[0], device=x.device), last_pos]
        logits = F.linear(h_last, teacher.embed_w[:QWEN_VALID]).float()
        return F.log_softmax(logits, dim=-1)

    # Group models by (lang, vocab_size) so teacher/unigram baselines are computed once per vocab
    by_group: dict[tuple[str, int], list[Path]] = {}
    for name in model_names:
        mdir = TD_MODELS_DIR / name
        vmap = json.loads((mdir / "vocab_map.json").read_text(encoding="utf-8"))
        key = (vmap["lang"], int(vmap["vocab_size"]))
        by_group.setdefault(key, []).append(mdir)

    # Cache teacher full-vocab next-word accuracy per language (independent of V)
    teacher_word_cache: dict[tuple[str, str], dict] = {}
    full_report: dict = {"groups": {}, "models": {}}

    for (lang, vocab_size), mdirs in by_group.items():
        data_dir = SCRATCH_DIR / "data" / lang
        vmap = json.loads((mdirs[0] / "vocab_map.json").read_text(encoding="utf-8"))
        teacher_head = teacher.make_permuted_head(vmap["qwen_ids"])
        lut_np = build_qwen_to_student_lut(vmap)
        lut_gpu = torch.from_numpy(lut_np.astype(np.int64)).to(device)
        vc_student = VocabClassifier(vmap["qwen_ids"], tb, other_idx=int(vmap["other"]))

        val_lines = [
            ln.strip()
            for ln in (data_dir / "val" / "keyboard_val.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ][: args.max_val_lines]
        eval_path = EVAL_CORPUS_DIR / f"{lang}.txt"
        eval_lines = (
            [
                ln.strip()
                for ln in eval_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            if eval_path.is_file()
            else []
        )
        datasets = {"val_keyboard": (val_lines, args.max_word_cases)}
        if eval_lines:
            datasets["eval_corpus"] = (eval_lines, 1000)

        gkey = f"{lang}_v{vocab_size}"
        g_res: dict = {"lang": lang, "vocab_size": vocab_size, "unigram": {}, "teacher": {}}

        # Wrap teacher so eval_token_metrics works cleanly with FusedQwen3Teacher
        class _TeacherAdapter:
            def __init__(self, ft: FusedQwen3Teacher):
                self._ft = ft
                self.model = type("_M", (), {"embed_tokens": type("_E", (), {"weight": ft.embed_w})()})()

            def hidden(self, x: torch.Tensor) -> torch.Tensor:
                return self._ft.hidden(x)

        t_adapter = _TeacherAdapter(teacher)

        for dname, (dlines, max_wc) in datasets.items():
            g_res["unigram"][dname] = eval_unigram_baseline(lang, dlines, tk, vmap, data_dir, max_word_cases=max_wc)
            tok_m = eval_token_metrics(
                dlines, lang, tk, t_adapter, teacher_head, None, lut_gpu, device, is_teacher_full=True
            )
            if (lang, dname) not in teacher_word_cache:
                teacher_word_cache[(lang, dname)] = eval_next_word_accuracy(
                    dlines, lang, tk, teacher_last_lp, vc_full, None, device, max_cases=max_wc, batch_size=32
                )
            g_res["teacher"][dname] = {**tok_m, **teacher_word_cache[(lang, dname)]}
            print(
                f"[TEACHER {lang} V={vocab_size} {dname}] ppl_v={tok_m['ppl_v']:.2f} "
                f"ppl_full={tok_m['ppl_full']:.2f} bpb_full={tok_m['bpb_full']:.4f} "
                f"word_top1/3={g_res['teacher'][dname]['word_top1'] * 100:.1f}%/"
                f"{g_res['teacher'][dname]['word_top3'] * 100:.1f}%",
                flush=True,
            )

        full_report["groups"][gkey] = g_res

        for mdir in mdirs:
            mname = mdir.name
            student, _ = load_student(mdir, device=device, dtype=torch.float32)
            use_recipes = (
                STANDARD_RECIPES
                if mname in quant_set
                else [STANDARD_RECIPES[0], STANDARD_RECIPES[1], STANDARD_RECIPES[3]]
            )
            m_res: dict = {
                "model": mname,
                "lang": lang,
                "vocab_size": vocab_size,
                "params": student.cfg.param_count(),
                "unigram": g_res["unigram"],
                "teacher": g_res["teacher"],
                "recipes": {},
            }
            for rec in use_recipes:
                sim = SimQuantDecoder(student, rec)
                pb = estimate_packed_bytes(student.cfg, rec)
                r_res: dict = {"packed_bytes": pb, "packed_mb": round(pb / (1024 * 1024), 3)}
                last_lp_fn = _make_last_lp_fn(sim, use_bf16=False)
                for dname, (dlines, max_wc) in datasets.items():
                    tok_m = eval_token_metrics(dlines, lang, tk, t_adapter, teacher_head, sim.forward, lut_gpu, device)
                    word_m = eval_next_word_accuracy(
                        dlines, lang, tk, last_lp_fn, vc_student, lut_np, device, max_cases=max_wc, batch_size=64
                    )
                    r_res[dname] = {**tok_m, **word_m}
                m_res["recipes"][rec.name] = r_res
                vk = r_res["val_keyboard"]
                ec = r_res.get("eval_corpus", {})
                print(
                    f"  [{mname:18s} {rec.name:18s} {r_res['packed_mb']:5.2f}MB] "
                    f"val: kl={vk['kl_to_teacher']:.4f} ppl={vk['ppl_v']:6.2f} "
                    f"t1/3={vk['top1_agree_teacher'] * 100:5.1f}/{vk['top3_agree_teacher'] * 100:5.1f}% "
                    f"w1/3={vk['word_top1'] * 100:4.1f}/{vk['word_top3'] * 100:4.1f}% | "
                    f"eval: ppl={ec.get('ppl_v', 0):5.2f} w1/3={ec.get('word_top1', 0) * 100:4.1f}/"
                    f"{ec.get('word_top3', 0) * 100:4.1f}%",
                    flush=True,
                )
            full_report["models"][mname] = m_res
            if args.update_train_json:
                _update_train_json(mdir, m_res)
            del student
            if device.type == "cuda":
                torch.cuda.empty_cache()

    full_report["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        prev.setdefault("groups", {}).update(full_report["groups"])
        prev.setdefault("models", {}).update(full_report["models"])
        prev["elapsed_s"] = full_report["elapsed_s"]
        full_report = prev
    args.out.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full eval report to {args.out} in {full_report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
