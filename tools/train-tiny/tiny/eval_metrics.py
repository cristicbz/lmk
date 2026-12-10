"""Held-out keyboard & eval/corpus evaluation: PPL, BPB, KL, token agreement, and next-WORD top-1/top-3."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import regex
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .config import (
    EVAL_CORPUS_DIR,
    LEXICON_DIR,
    QWEN_EOS,
    QWEN_VALID,
    SCRATCH_DIR,
    get_lang_prompt,
    resolve_teacher_dir,
)
from .model import Qwen3Decoder, load_student, load_teacher
from .quant_sim import STANDARD_RECIPES, QuantRecipe, SimQuantDecoder, estimate_packed_bytes
from .train import PermutedTeacherHead
from .vocab import build_qwen_to_student_lut, load_token_bytes

WORD_CHAR_RE = regex.compile(r"[\p{L}\p{M}\p{N}'’-]")
WORD_SPAN_RE = regex.compile(r"[\p{L}\p{M}\p{N}'’-]+")
RO_CEDILLA_TABLE = str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"})


def canon_word(word: str, lang: str) -> str:
    w = word.replace("’", "'").strip("'-")
    if lang == "ro":
        w = w.translate(RO_CEDILLA_TABLE)
    return w


def extract_word_cases(lines: list[str], lang: str) -> list[tuple[str, str]]:
    """Extract (context_before_word, target_word) pairs matching eval/."""
    cases: list[tuple[str, str]] = []
    for line in lines:
        for m in WORD_SPAN_RE.finditer(line):
            raw = m.group(0)
            s = m.start()
            # Strip leading apostrophes/hyphens matching client/eval word splitting
            lead_strip = len(raw) - len(raw.lstrip("'-’"))
            w = raw.strip("'-’")
            if not w or not regex.search(r"\p{L}", w):
                continue
            ctx = line[: s + lead_strip]
            cases.append((ctx, canon_word(w, lang)))
    return cases


class VocabClassifier:
    """Precomputed token byte & word/boundary masks over a student or full Qwen vocabulary."""

    def __init__(self, qwen_ids: list[int], token_bytes: dict[int, bytes], other_idx: int | None) -> None:
        self.vocab_size = len(qwen_ids)
        self.other_idx = other_idx
        self.texts: list[str | None] = [None] * self.vocab_size
        self.is_boundary = np.zeros(self.vocab_size, dtype=bool)
        self.valid_bare_word = np.zeros(self.vocab_size, dtype=bool)
        self.valid_space_word = np.zeros(self.vocab_size, dtype=bool)
        self.valid_word_cont = np.zeros(self.vocab_size, dtype=bool)

        for idx, qid in enumerate(qwen_ids):
            if qid < 0:
                continue
            if qid == QWEN_EOS:
                self.is_boundary[idx] = True
                continue
            b = token_bytes.get(qid)
            if b is None:
                continue
            try:
                s = b.decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.texts[idx] = s
            if not s:
                continue
            c0 = s[0]
            if not WORD_CHAR_RE.fullmatch(c0):
                self.is_boundary[idx] = True
            # Check valid pure word start/continuation (all chars WORD_CHAR)
            if all(WORD_CHAR_RE.fullmatch(ch) for ch in s):
                self.valid_word_cont[idx] = True
                if c0 not in ("'", "’", "-"):
                    self.valid_bare_word[idx] = True
            elif c0 == " " and len(s) > 1 and all(WORD_CHAR_RE.fullmatch(ch) for ch in s[1:]):
                if s[1] not in ("'", "’", "-"):
                    self.valid_space_word[idx] = True


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


@torch.no_grad()
def eval_token_metrics(
    lines: list[str],
    lang: str,
    tk: Tokenizer,
    teacher: Qwen3Decoder,
    teacher_head: PermutedTeacherHead,
    student_fn,
    lut_gpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
    seq_len: int = 256,
    is_teacher_full: bool = False,
) -> dict[str, float]:
    """Compute token PPL, BPB, KL(teacher || student), top-1/top-3 agreement with teacher."""
    prompt_text = get_lang_prompt(lang)
    prompt_ids = tk.encode(prompt_text, add_special_tokens=False).ids
    prompt_len = len(prompt_ids)

    seqs: list[np.ndarray] = []
    total_utf8_bytes = 0
    for ln in lines:
        ids = [min(t, QWEN_VALID - 1) for t in tk.encode(ln, add_special_tokens=False).ids]
        full = (prompt_ids + ids)[:seq_len]
        if len(full) <= prompt_len:
            continue
        seqs.append(np.asarray(full, dtype=np.int64))
        used_text = tk.decode(full[prompt_len:])
        total_utf8_bytes += len(used_text.encode("utf-8"))

    kl_sum = 0.0
    ce_sum = 0.0
    t_ce_v_sum = 0.0
    t_ce_full_sum = 0.0
    top1_agree = 0
    top3_agree = 0
    gt_top1 = 0
    gt_top3 = 0
    total_toks = 0
    other_toks = 0
    other_idx = teacher_head.vocab_size - 1

    for b0 in range(0, len(seqs), batch_size):
        chunk = seqs[b0 : b0 + batch_size]
        max_len = max(len(x) for x in chunk)
        pad_q = np.full((len(chunk), max_len), QWEN_EOS, dtype=np.int64)
        mask = np.zeros((len(chunk), max_len - 1), dtype=bool)
        for i, arr in enumerate(chunk):
            pad_q[i, : len(arr)] = arr
            mask[i, prompt_len - 1 : len(arr) - 1] = True

        q_t = torch.from_numpy(pad_q).to(device)
        m_t = torch.from_numpy(mask).to(device)
        q_in = q_t[:, :-1]
        q_tgt = q_t[:, 1:][m_t]
        s_in = lut_gpu[q_in]
        s_tgt = lut_gpu[q_tgt]

        h_t = teacher.hidden(q_in)[m_t]
        t_log_p_v, t_p_v = teacher_head.log_probs_and_probs(h_t)
        t_top1 = t_log_p_v.argmax(dim=-1)
        t_ce_v_sum += float(F.nll_loss(t_log_p_v, s_tgt, reduction="sum").item())

        if is_teacher_full:
            # Compute teacher full-vocab NLL in chunks
            for c0 in range(0, h_t.shape[0], 512):
                c1 = min(c0 + 512, h_t.shape[0])
                full_logits = F.linear(h_t[c0:c1], teacher.model.embed_tokens.weight[:QWEN_VALID]).float()
                full_lp = F.log_softmax(full_logits, dim=-1)
                t_ce_full_sum += float(F.nll_loss(full_lp, q_tgt[c0:c1], reduction="sum").item())
                top3_f = full_lp.topk(3, dim=-1).indices
                gt_top1 += int((top3_f[:, 0] == q_tgt[c0:c1]).sum().item())
                gt_top3 += int((top3_f == q_tgt[c0:c1, None]).any(dim=-1).sum().item())
            ce_sum = t_ce_v_sum
            top1_agree += int(s_tgt.numel())
            top3_agree += int(s_tgt.numel())
        else:
            s_logits = student_fn(s_in)[m_t].float()
            s_log_p = F.log_softmax(s_logits, dim=-1)
            kl_sum += float((t_p_v * (t_log_p_v - s_log_p)).sum().item())
            ce_sum += float(F.nll_loss(s_log_p, s_tgt, reduction="sum").item())
            top3_s = s_log_p.topk(3, dim=-1).indices
            top1_agree += int((top3_s[:, 0] == t_top1).sum().item())
            top3_agree += int((top3_s == t_top1[:, None]).any(dim=-1).sum().item())
            gt_top1 += int((top3_s[:, 0] == s_tgt).sum().item())
            gt_top3 += int((top3_s == s_tgt[:, None]).any(dim=-1).sum().item())

        other_toks += int((s_tgt == other_idx).sum().item())
        total_toks += int(s_tgt.numel())

    ce = ce_sum / max(1, total_toks)
    kl = kl_sum / max(1, total_toks)
    bpb = (ce_sum / math.log(2.0)) / max(1, total_utf8_bytes)
    res = {
        "tokens": total_toks,
        "bytes": total_utf8_bytes,
        "other_frac": round(other_toks / max(1, total_toks), 5),
        "ce_v": round(ce, 5),
        "ppl_v": round(math.exp(min(ce, 20.0)), 3),
        "bpb_v": round(bpb, 4),
        "kl_to_teacher": round(kl, 5),
        "top1_agree_teacher": round(top1_agree / max(1, total_toks), 5),
        "top3_agree_teacher": round(top3_agree / max(1, total_toks), 5),
        "gt_tok_top1": round(gt_top1 / max(1, total_toks), 5),
        "gt_tok_top3": round(gt_top3 / max(1, total_toks), 5),
    }
    if is_teacher_full:
        ce_f = t_ce_full_sum / max(1, total_toks)
        res["ce_full"] = round(ce_f, 5)
        res["ppl_full"] = round(math.exp(min(ce_f, 20.0)), 3)
        res["bpb_full"] = round((t_ce_full_sum / math.log(2.0)) / max(1, total_utf8_bytes), 4)
    return res


@torch.no_grad()
def eval_next_word_accuracy(
    lines: list[str],
    lang: str,
    tk: Tokenizer,
    forward_last_logprobs,
    vc: VocabClassifier,
    lut_np: np.ndarray | None,
    device: torch.device,
    max_cases: int = 500,
    beam_size: int = 12,
    max_word_tokens: int = 4,
    batch_size: int = 64,
    min_end_prob: float = 0.1,
) -> dict[str, float]:
    """Exact beam-search next-word top-1 / top-3 accuracy over token paths."""
    prompt_text = get_lang_prompt(lang)
    cases = extract_word_cases(lines, lang)[:max_cases]
    if not cases:
        return {"n_words": 0, "word_top1": 0.0, "word_top3": 0.0, "word_top1_ci": 0.0, "word_top3_ci": 0.0}

    bound_mask_gpu = torch.from_numpy(vc.is_boundary).to(device)
    bare_mask_gpu = torch.from_numpy(vc.valid_bare_word).to(device)
    space_mask_gpu = torch.from_numpy(vc.valid_space_word).to(device)
    cont_mask_gpu = torch.from_numpy(vc.valid_word_cont).to(device)
    min_end_lp = math.log(min_end_prob)

    def map_ids(q_ids: list[int]) -> list[int]:
        if lut_np is None:
            return [min(t, QWEN_VALID - 1) for t in q_ids]
        return [int(lut_np[min(t, QWEN_VALID - 1)]) for t in q_ids]

    def run_batched_last_lp(seqs: list[list[int]]) -> torch.Tensor:
        out_chunks: list[torch.Tensor] = []
        for i0 in range(0, len(seqs), batch_size):
            sub = seqs[i0 : i0 + batch_size]
            ml = max(len(s) for s in sub)
            pad_id = vc.other_idx if vc.other_idx is not None else QWEN_EOS
            arr = np.full((len(sub), ml), pad_id, dtype=np.int64)
            lens = np.empty(len(sub), dtype=np.int64)
            for j, s in enumerate(sub):
                arr[j, : len(s)] = s
                lens[j] = len(s) - 1
            x = torch.from_numpy(arr).to(device)
            lp = forward_last_logprobs(x, torch.from_numpy(lens).to(device))
            out_chunks.append(lp)
        return torch.cat(out_chunks, dim=0)

    # Prepare healed prefix for every word case
    # If context ends with a single space (" "), peel that trailing space so Qwen predicts " word" naturally!
    prefixes: list[list[int]] = []
    need_space: list[bool] = []
    targets: list[str] = []
    for ctx, tgt in cases:
        if ctx.endswith(" ") and len(ctx) >= 1:
            base_ctx = prompt_text + ctx[:-1]
            want_sp = True
        else:
            base_ctx = prompt_text + ctx
            want_sp = False
        q_ids = tk.encode(base_ctx, add_special_tokens=False).ids
        prefixes.append(map_ids(q_ids))
        need_space.append(want_sp)
        targets.append(tgt)

    # Step 0: compute context logprobs for all cases in one batched pass
    ctx_lps = run_batched_last_lp(prefixes)

    # Active beams per case: list of (case_idx, token_path, text_so_far, logp)
    finished: list[dict[str, float]] = [{} for _ in range(len(cases))]
    active: list[tuple[int, list[int], str, float]] = []

    for ci in range(len(cases)):
        lp0 = ctx_lps[ci]
        mask = space_mask_gpu if need_space[ci] else bare_mask_gpu
        masked_lp = lp0.masked_fill(~mask, -1e9)
        vals, idxs = masked_lp.topk(beam_size)
        for v, tid in zip(vals.tolist(), idxs.tolist(), strict=True):
            if v < -1e8:
                continue
            txt = vc.texts[tid]
            if txt is None:
                continue
            word_part = txt[1:] if need_space[ci] else txt
            active.append((ci, [tid], word_part, v))

    # Expand multi-token beams up to max_word_tokens
    for step in range(max_word_tokens):
        if not active:
            break
        eval_seqs = [prefixes[ci] + path for ci, path, _, _ in active]
        step_lps = run_batched_last_lp(eval_seqs)

        # Compute boundary log-prob for every active beam
        bound_lps = torch.logsumexp(step_lps.masked_fill(~bound_mask_gpu[None, :], -1e9), dim=-1).tolist()

        # Group expansions per case
        next_by_case: dict[int, list[tuple[list[int], str, float]]] = {}
        cont_masked = step_lps.masked_fill(~cont_mask_gpu[None, :], -1e9)
        top_vals, top_idxs = cont_masked.topk(min(6, beam_size), dim=-1)
        top_vals_l = top_vals.tolist()
        top_idxs_l = top_idxs.tolist()

        for bi, (ci, path, wtxt, lp_so_far) in enumerate(active):
            blp = bound_lps[bi]
            if blp >= min_end_lp:
                cw = canon_word(wtxt, lang)
                if cw:
                    score = lp_so_far + blp
                    prev = finished[ci].get(cw, -math.inf)
                    finished[ci][cw] = _logaddexp(prev, score)

            if step + 1 < max_word_tokens and len(wtxt) < 20:
                for tv, tid in zip(top_vals_l[bi], top_idxs_l[bi], strict=True):
                    if tv < -1e8:
                        continue
                    piece = vc.texts[tid]
                    if piece is None:
                        continue
                    nxt_lp = lp_so_far + tv
                    # Prune beams way below current 3rd-best finished word
                    next_by_case.setdefault(ci, []).append((path + [tid], wtxt + piece, nxt_lp))

        new_active: list[tuple[int, list[int], str, float]] = []
        for ci, cands in next_by_case.items():
            cands.sort(key=lambda x: -x[2])
            for path, wtxt, lp in cands[:beam_size]:
                new_active.append((ci, path, wtxt, lp))
        active = new_active

    hit1 = hit3 = hit1_ci = hit3_ci = 0
    for ci, tgt in enumerate(targets):
        ranked = sorted(finished[ci].items(), key=lambda x: -x[1])
        top3 = [w for w, _ in ranked[:3]]
        top3_ci = [w.lower() for w in top3]
        if top3 and top3[0] == tgt:
            hit1 += 1
        if tgt in top3:
            hit3 += 1
        if top3_ci and top3_ci[0] == tgt.lower():
            hit1_ci += 1
        if tgt.lower() in top3_ci:
            hit3_ci += 1

    n = len(targets)
    return {
        "n_words": n,
        "word_top1": round(hit1 / n, 5),
        "word_top3": round(hit3 / n, 5),
        "word_top1_ci": round(hit1_ci / n, 5),
        "word_top3_ci": round(hit3_ci / n, 5),
    }


def eval_unigram_baseline(
    lang: str,
    lines: list[str],
    tk: Tokenizer,
    vmap: dict,
    data_dir: Path,
    max_word_cases: int = 500,
) -> dict[str, float]:
    """Unigram token PPL/BPB on V+OTHER (from train corpus counts) + lexicon unigram next-word top-1/top-3."""
    counts = np.load(data_dir / "token_counts_raw.npy").astype(np.float64)
    lut = build_qwen_to_student_lut(vmap)
    v = int(vmap["vocab_size"])
    s_counts = np.zeros(v, dtype=np.float64)
    np.add.at(s_counts, lut, counts[:QWEN_VALID])
    # Laplace smoothing (+1)
    probs = (s_counts + 1.0) / (s_counts.sum() + v)
    log_probs = np.log(probs)

    ce_sum = 0.0
    total_toks = 0
    total_bytes = 0
    for ln in lines:
        ids = [min(t, QWEN_VALID - 1) for t in tk.encode(ln, add_special_tokens=False).ids]
        if not ids:
            continue
        s_ids = lut[np.asarray(ids, dtype=np.int64)]
        ce_sum += float(-log_probs[s_ids].sum())
        total_toks += len(s_ids)
        total_bytes += len(ln.encode("utf-8"))

    # Lexicon top-3 words for next-word baseline
    lex_path = LEXICON_DIR / f"{lang}.tsv.gz"
    top_words: list[str] = []
    if lex_path.is_file():
        rows = []
        with gzip.open(lex_path, "rt", encoding="utf-8") as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 2 and p[1].isdigit():
                    rows.append((p[0], int(p[1])))
        rows.sort(key=lambda r: -r[1])
        top_words = [canon_word(w, lang) for w, _ in rows[:10]]
        top_words = [w for w in top_words if w][:3]

    cases = extract_word_cases(lines, lang)[:max_word_cases]
    hit1 = hit3 = hit1_ci = hit3_ci = 0
    top_ci = [w.lower() for w in top_words]
    for _, tgt in cases:
        if top_words and top_words[0] == tgt:
            hit1 += 1
        if tgt in top_words:
            hit3 += 1
        if top_ci and top_ci[0] == tgt.lower():
            hit1_ci += 1
        if tgt.lower() in top_ci:
            hit3_ci += 1

    ce = ce_sum / max(1, total_toks)
    n = max(1, len(cases))
    return {
        "tokens": total_toks,
        "ce_v": round(ce, 5),
        "ppl_v": round(math.exp(min(ce, 20.0)), 3),
        "bpb_v": round((ce_sum / math.log(2.0)) / max(1, total_bytes), 4),
        "unigram_top3_words": top_words,
        "n_words": len(cases),
        "word_top1": round(hit1 / n, 5),
        "word_top3": round(hit3 / n, 5),
        "word_top1_ci": round(hit1_ci / n, 5),
        "word_top3_ci": round(hit3_ci / n, 5),
    }


def _make_last_lp_fn(model_obj, use_bf16: bool = False):
    def fn(x: torch.Tensor, last_pos: torch.Tensor) -> torch.Tensor:
        if use_bf16 and x.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model_obj.hidden(x)
                h_last = h[torch.arange(x.shape[0], device=x.device), last_pos]
                logits = model_obj.logits(h_last)
        else:
            h = model_obj.hidden(x)
            h_last = h[torch.arange(x.shape[0], device=x.device), last_pos]
            logits = model_obj.logits(h_last)
        return F.log_softmax(logits.float(), dim=-1)

    return fn


def evaluate_model_suite(
    model_dir: Path,
    recipes: list[QuantRecipe] | None = None,
    max_val_lines: int = 200,
    max_word_cases_val: int = 400,
    include_teacher: bool = True,
    device: torch.device | None = None,
) -> dict:
    """Comprehensive evaluation of a student handoff dir, optional quant recipes, teacher, and unigram."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, vmap = load_student(model_dir, device=dev, dtype=torch.float32)
    lang = vmap["lang"]
    data_dir = SCRATCH_DIR / "data" / lang

    teacher_dir = resolve_teacher_dir()
    tk = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    tb = load_token_bytes(teacher_dir)
    teacher = load_teacher(device=dev, dtype=torch.bfloat16, teacher_dir=teacher_dir)
    teacher_head = PermutedTeacherHead(teacher, vmap["qwen_ids"])

    lut_np = build_qwen_to_student_lut(vmap)
    lut_gpu = torch.from_numpy(lut_np.astype(np.int64)).to(dev)
    vc_student = VocabClassifier(vmap["qwen_ids"], tb, other_idx=int(vmap["other"]))

    val_lines = [
        ln.strip()
        for ln in (data_dir / "val" / "keyboard_val.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ][:max_val_lines]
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

    datasets = {"val_keyboard": (val_lines, max_word_cases_val)}
    if eval_lines:
        datasets["eval_corpus"] = (eval_lines, 1000)

    out: dict = {
        "model_dir": str(model_dir),
        "lang": lang,
        "vocab_size": student.cfg.vocab_size,
        "params": student.cfg.param_count(),
        "unigram": {},
        "teacher": {},
        "recipes": {},
    }

    for dname, (dlines, max_wc) in datasets.items():
        out["unigram"][dname] = eval_unigram_baseline(lang, dlines, tk, vmap, data_dir, max_word_cases=max_wc)

    if include_teacher:
        vc_full = VocabClassifier(list(range(QWEN_VALID)), tb, other_idx=None)

        def teacher_last_lp(x: torch.Tensor, last_pos: torch.Tensor) -> torch.Tensor:
            h = teacher.hidden(x)
            h_last = h[torch.arange(x.shape[0], device=x.device), last_pos]
            logits = F.linear(h_last, teacher.model.embed_tokens.weight[:QWEN_VALID]).float()
            return F.log_softmax(logits, dim=-1)

        for dname, (dlines, max_wc) in datasets.items():
            tok_m = eval_token_metrics(
                dlines, lang, tk, teacher, teacher_head, None, lut_gpu, dev, is_teacher_full=True
            )
            word_m = eval_next_word_accuracy(
                dlines, lang, tk, teacher_last_lp, vc_full, None, dev, max_cases=max_wc, batch_size=32
            )
            out["teacher"][dname] = {**tok_m, **word_m}

    use_recipes = recipes if recipes is not None else [STANDARD_RECIPES[0], STANDARD_RECIPES[1]]
    for rec in use_recipes:
        sim = SimQuantDecoder(student, rec)
        packed_b = estimate_packed_bytes(student.cfg, rec)
        r_res: dict = {"packed_bytes": packed_b, "packed_mb": round(packed_b / (1024 * 1024), 3)}
        last_lp_fn = _make_last_lp_fn(sim, use_bf16=False)
        for dname, (dlines, max_wc) in datasets.items():
            tok_m = eval_token_metrics(dlines, lang, tk, teacher, teacher_head, sim.forward, lut_gpu, dev)
            word_m = eval_next_word_accuracy(
                dlines, lang, tk, last_lp_fn, vc_student, lut_np, dev, max_cases=max_wc, batch_size=64
            )
            r_res[dname] = {**tok_m, **word_m}
        out["recipes"][rec.name] = r_res

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate distilled student vs teacher & unigram")
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--recipes", default="f32,bf16")
    ap.add_argument("--max-val-lines", type=int, default=200)
    ap.add_argument("--max-word-cases", type=int, default=400)
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--update-train-json", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rmap = {r.name: r for r in STANDARD_RECIPES}
    wanted = [rmap[n.strip()] for n in args.recipes.split(",") if n.strip()]
    res = evaluate_model_suite(
        model_dir=args.model_dir,
        recipes=wanted,
        max_val_lines=args.max_val_lines,
        max_word_cases_val=args.max_word_cases,
        include_teacher=not args.no_teacher,
    )
    if args.update_train_json:
        tj_path = args.model_dir / "train.json"
        if tj_path.is_file():
            tj = json.loads(tj_path.read_text(encoding="utf-8"))
            tj["eval_suite"] = res
            tmp = args.model_dir / ".train.json.tmp"
            tmp.write_text(json.dumps(tj, indent=2) + "\n", encoding="utf-8")
            tmp.rename(tj_path)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
