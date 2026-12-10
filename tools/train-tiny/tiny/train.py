"""Online knowledge distillation trainer sharing one bf16 Qwen3-ASR-0.6B teacher across 1..N students."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .config import (
    QWEN_EOS,
    QWEN_VALID,
    SCRATCH_DIR,
    STUDENT_PRESETS,
    TD_MODELS_DIR,
    Qwen3Config,
    get_lang_prompt,
    resolve_teacher_dir,
)
from .data import MixedTokenDataset
from .fast_teacher import FusedQwen3Teacher
from .model import Qwen3Decoder, load_teacher
from .vocab import build_qwen_to_student_lut


class PermutedTeacherHead:
    """Split teacher lm_head into kept [V-1, H] and other [QWEN_VALID-(V-1), H] for exact chunked KL."""

    def __init__(self, teacher: Qwen3Decoder, qwen_ids: list[int]) -> None:
        kept_ids = [qid for qid in qwen_ids if qid >= 0]
        kept_set = set(kept_ids)
        other_ids = [i for i in range(QWEN_VALID) if i not in kept_set]

        embed = teacher.model.embed_tokens.weight.detach()
        device = embed.device
        kept_idx = torch.tensor(kept_ids, dtype=torch.long, device=device)
        other_idx = torch.tensor(other_ids, dtype=torch.long, device=device)
        self.w_kept = embed.index_select(0, kept_idx).contiguous()
        self.w_other = embed.index_select(0, other_idx).contiguous()
        self.vocab_size = len(kept_ids) + 1

    @torch.no_grad()
    def log_probs_and_probs(self, h_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact fp32 teacher log-probs & probs over [kept..., OTHER] for h_chunk [C, H]."""
        hc = h_chunk.to(self.w_kept.dtype)
        lk = F.linear(hc, self.w_kept).float()
        lo = F.linear(hc, self.w_other).float()
        lse_other = torch.logsumexp(lo, dim=-1, keepdim=True)
        logits = torch.cat([lk, lse_other], dim=-1)
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        return log_p, p


def _student_chunk_loss_eager(
    s_logits: torch.Tensor,
    t_p: torch.Tensor,
    target_dist: torch.Tensor,
    tgt_c: torch.Tensor,
    scale: float,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s_log_p = F.log_softmax(s_logits.float(), dim=-1)
    s_p = s_log_p.exp()
    xent_t = -(t_p * s_log_p).sum()
    ce = F.nll_loss(s_log_p, tgt_c, reduction="sum")
    top1 = s_logits.argmax(dim=-1)
    dz = (s_p - target_dist) * scale
    return (dz.to(torch.bfloat16) if out_bf16 else dz), xent_t, ce, top1


_student_chunk_loss_compiled = None


def _get_student_chunk_loss(use_cuda: bool):
    global _student_chunk_loss_compiled
    if not use_cuda:
        return _student_chunk_loss_eager
    if _student_chunk_loss_compiled is None:
        _student_chunk_loss_compiled = torch.compile(_student_chunk_loss_eager, mode="default")
    return _student_chunk_loss_compiled


def chunked_kd_step(
    h_t_valid: torch.Tensor,
    teacher_head: PermutedTeacherHead,
    students: list[Qwen3Decoder],
    h_s_valids: list[torch.Tensor],
    target_s_valid: torch.Tensor,
    alpha_kd: float = 0.85,
    chunk_tokens: int = 1024,
    grad_scale: float = 1.0,
    use_bf16_head: bool = True,
) -> list[dict[str, float]]:
    """Exact chunked KD+CE backward shared across all students using closed-form logit gradients.

    Analytically, for L = (1/N) * sum [ alpha * KL(p_t || p_s) + (1-alpha) * CE(y, p_s) ],
    dL/dz = (1/N) * (p_s - (alpha * p_t + (1-alpha) * one_hot(y))).
    Computing dL/dz under no_grad avoids allocating any [C, V] autograd graph while staying
    mathematically identical to full autograd through log_softmax + KL + CE.
    """
    n_tok = int(h_t_valid.shape[0])
    n_students = len(students)
    dev = h_t_valid.device
    grad_hs = [torch.empty_like(h) for h in h_s_valids]
    kl_accs = [torch.zeros((), dtype=torch.float32, device=dev) for _ in range(n_students)]
    ce_accs = [torch.zeros((), dtype=torch.float32, device=dev) for _ in range(n_students)]
    top1_accs = [torch.zeros((), dtype=torch.int64, device=dev) for _ in range(n_students)]
    scale = grad_scale / float(n_tok)

    # Pre-cast student embedding weights once per step for fast bf16 matmuls if enabled
    use_bf16 = use_bf16_head and h_t_valid.is_cuda
    e_mats = [
        (
            s.model.embed_tokens.weight.detach().to(torch.bfloat16)
            if use_bf16
            else s.model.embed_tokens.weight.detach().float()
        )
        for s in students
    ]
    grad_es = [torch.zeros_like(s.model.embed_tokens.weight, dtype=torch.float32) for s in students]
    chunk_loss_fn = _get_student_chunk_loss(use_bf16)

    with torch.no_grad():
        for s0 in range(0, n_tok, chunk_tokens):
            s1 = min(s0 + chunk_tokens, n_tok)
            c_len = s1 - s0
            t_log_p, t_p = teacher_head.log_probs_and_probs(h_t_valid[s0:s1])
            t_top1 = t_log_p.argmax(dim=-1)
            tgt_c = target_s_valid[s0:s1]
            rows = torch.arange(c_len, device=tgt_c.device)

            # Combined soft target distribution: alpha * t_p + (1 - alpha) * one_hot(tgt_c)
            target_dist = t_p.mul(alpha_kd)
            target_dist[rows, tgt_c] += 1.0 - alpha_kd

            # Teacher negative entropy sum(t_p * t_log_p)
            t_neg_ent = (t_p * t_log_p).sum()

            for idx in range(n_students):
                h_c = h_s_valids[idx][s0:s1].detach()
                h_mm = h_c.to(torch.bfloat16) if use_bf16 else h_c.float()
                s_logits = F.linear(h_mm, e_mats[idx])
                dz_mm, xent_t, ce_c, s_top1 = chunk_loss_fn(s_logits, t_p, target_dist, tgt_c, scale, use_bf16)

                kl_accs[idx].add_(t_neg_ent + xent_t)
                ce_accs[idx].add_(ce_c)
                top1_accs[idx].add_((s_top1 == t_top1).sum())

                if use_bf16:
                    grad_hs[idx][s0:s1] = (dz_mm @ e_mats[idx]).to(grad_hs[idx].dtype)
                    grad_es[idx].add_((dz_mm.T @ h_mm).float())
                else:
                    grad_hs[idx][s0:s1] = (dz_mm @ e_mats[idx]).to(grad_hs[idx].dtype)
                    grad_es[idx].add_(dz_mm.T @ h_mm)

    for idx, student in enumerate(students):
        w = student.model.embed_tokens.weight
        if w.grad is None:
            w.grad = grad_es[idx].to(w.dtype)
        else:
            w.grad.add_(grad_es[idx].to(w.dtype))
        h_s_valids[idx].backward(grad_hs[idx])

    # Single host sync for all students & metrics (instead of 3 syncs per chunk)
    packed = torch.stack(
        [torch.stack([kl_accs[i], ce_accs[i], top1_accs[i].float()]) for i in range(n_students)]
    ).cpu()
    metrics: list[dict[str, float]] = []
    for idx in range(n_students):
        kl = float(packed[idx, 0].item()) / n_tok
        ce = float(packed[idx, 1].item()) / n_tok
        t1 = float(packed[idx, 2].item()) / n_tok
        metrics.append(
            {
                "loss": alpha_kd * kl + (1.0 - alpha_kd) * ce,
                "kl": kl,
                "ce": ce,
                "ppl": math.exp(min(ce, 20.0)),
                "top1_agree": t1,
            }
        )
    return metrics


def make_optimizer(model: Qwen3Decoder, peak_lr: float, weight_decay: float = 0.05) -> torch.optim.Optimizer:
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos)


def build_val_batches(
    val_path: Path,
    lang: str,
    tk: Tokenizer,
    seq_len: int = 192,
    max_seqs: int = 192,
) -> list[np.ndarray]:
    prompt_ids = tk.encode(get_lang_prompt(lang), add_special_tokens=False).ids
    lines = [ln.strip() for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_seqs]
    encs = tk.encode_batch(lines, add_special_tokens=False)
    seqs: list[np.ndarray] = []
    for enc in encs:
        ids = prompt_ids + [min(t, QWEN_VALID - 1) for t in enc.ids]
        ids = ids[:seq_len]
        if len(ids) > len(prompt_ids) + 2:
            seqs.append(np.asarray(ids, dtype=np.int64))
    return seqs


@torch.no_grad()
def evaluate_quick_val(
    teacher: Qwen3Decoder,
    teacher_head: PermutedTeacherHead,
    students: list[Qwen3Decoder],
    val_seqs: list[np.ndarray],
    prompt_len: int,
    lut_gpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> list[dict[str, float]]:
    for s in students:
        s.eval()
    n_students = len(students)
    kl_sums = [0.0] * n_students
    ce_sums = [0.0] * n_students
    t_ce_sum = 0.0
    top1_hits = [0] * n_students
    top3_hits = [0] * n_students
    total_toks = 0

    for b0 in range(0, len(val_seqs), batch_size):
        chunk = val_seqs[b0 : b0 + batch_size]
        max_len = max(len(x) for x in chunk)
        pad_q = np.full((len(chunk), max_len), QWEN_EOS, dtype=np.int64)
        mask = np.zeros((len(chunk), max_len - 1), dtype=bool)
        for i, arr in enumerate(chunk):
            pad_q[i, : len(arr)] = arr
            # Supervise predicting tokens at index >= prompt_len (i.e. input positions >= prompt_len - 1)
            mask[i, prompt_len - 1 : len(arr) - 1] = True

        q_t = torch.from_numpy(pad_q).to(device)
        m_t = torch.from_numpy(mask).to(device)
        q_in = q_t[:, :-1]
        s_in = lut_gpu[q_in]
        s_tgt = lut_gpu[q_t[:, 1:]][m_t]

        h_t = teacher.hidden(q_in)[m_t]
        t_log_p, t_p = teacher_head.log_probs_and_probs(h_t)
        t_top1 = t_log_p.argmax(dim=-1)
        t_ce_sum += float(F.nll_loss(t_log_p, s_tgt, reduction="sum").item())

        for idx, student in enumerate(students):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_s = student.hidden(s_in)[m_t]
                s_logits = student.logits(h_s)
            s_log_p = F.log_softmax(s_logits.float(), dim=-1)
            kl_sums[idx] += float((t_p * (t_log_p - s_log_p)).sum().item())
            ce_sums[idx] += float(F.nll_loss(s_log_p, s_tgt, reduction="sum").item())
            top1_hits[idx] += int((s_log_p.argmax(dim=-1) == t_top1).sum().item())
            top3 = s_log_p.topk(3, dim=-1).indices
            top3_hits[idx] += int((top3 == t_top1[:, None]).any(dim=-1).sum().item())

        total_toks += int(s_tgt.numel())

    for s in students:
        s.train()

    t_ce = t_ce_sum / max(1, total_toks)
    out = []
    for idx in range(n_students):
        kl = kl_sums[idx] / max(1, total_toks)
        ce = ce_sums[idx] / max(1, total_toks)
        out.append(
            {
                "val_tokens": total_toks,
                "val_kl": round(kl, 5),
                "val_ce": round(ce, 5),
                "val_ppl": round(math.exp(min(ce, 20.0)), 3),
                "val_teacher_ce": round(t_ce, 5),
                "val_teacher_ppl": round(math.exp(min(t_ce, 20.0)), 3),
                "val_top1_agree": round(top1_hits[idx] / max(1, total_toks), 5),
                "val_top3_agree": round(top3_hits[idx] / max(1, total_toks), 5),
            }
        )
    return out


def atomic_export_handoff(
    export_name: str,
    student: Qwen3Decoder,
    cfg: Qwen3Config,
    vmap: dict,
    train_meta: dict,
    save_dtype: torch.dtype = torch.float32,
    out_root: Path = TD_MODELS_DIR,
) -> Path:
    """Atomically write contract directory build/td-models/<export_name>/."""
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / f".tmp-{export_name}-{os.getpid()}"
    final_dir = out_root / export_name
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    (tmp_dir / "config.json").write_text(json.dumps(cfg.to_hf_dict(), indent=2) + "\n", encoding="utf-8")
    student.save_hf_safetensors(tmp_dir / "model.safetensors", dtype=save_dtype)

    contract_vmap = {
        "qwen_ids": vmap["qwen_ids"],
        "other": vmap["other"],
        "eos_student_id": vmap["eos_student_id"],
        "lang": vmap["lang"],
        "vocab_size": vmap["vocab_size"],
        "forced_count": vmap.get("forced_count", 0),
        "coverage": vmap.get("coverage", {}),
    }
    (tmp_dir / "vocab_map.json").write_text(json.dumps(contract_vmap, indent=2) + "\n", encoding="utf-8")
    (tmp_dir / "train.json").write_text(json.dumps(train_meta, indent=2) + "\n", encoding="utf-8")

    # Atomic swap
    backup_dir = out_root / f".old-{export_name}-{os.getpid()}"
    if final_dir.exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        final_dir.rename(backup_dir)
    tmp_dir.rename(final_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    return final_dir


@dataclass
class RunSpec:
    size: str
    export_name: str
    preset_lr: float


def run_training(args: argparse.Namespace) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang = args.lang
    data_dir = SCRATCH_DIR / "data" / lang
    vocab_path = SCRATCH_DIR / "vocab" / lang / f"vocab_{args.vocab_size}.json"
    vmap = json.loads(vocab_path.read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    vocab_size = int(vmap["vocab_size"])
    eos_student_id = int(vmap["eos_student_id"])

    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    suffix = f"-{args.export_suffix}" if args.export_suffix else ""
    specs: list[RunSpec] = []
    for sz in sizes:
        preset = STUDENT_PRESETS[sz]
        lr = args.lr if args.lr is not None else preset.peak_lr
        specs.append(RunSpec(size=sz, export_name=f"tiny-{lang}-{sz}{suffix}", preset_lr=lr))

    run_name = args.run_name or f"{lang}-{'_'.join(sizes)}-v{vocab_size}{suffix}"
    ckpt_dir = SCRATCH_DIR / "ckpt" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "metrics.jsonl"

    print(
        f"=== Starting run {run_name} on {device} | lang={lang} V={vocab_size} sizes={sizes} "
        f"tokens={args.tokens:,} B={args.batch_size}x{args.grad_accum} T={args.seq_len} alpha={args.alpha} ===",
        flush=True,
    )

    raw_teacher = load_teacher(device=device, dtype=torch.bfloat16)
    if args.no_fused_teacher:
        teacher = raw_teacher
        teacher_head = PermutedTeacherHead(teacher, vmap["qwen_ids"])
    else:
        teacher = FusedQwen3Teacher(raw_teacher)
        del raw_teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()
        teacher_head = teacher.make_permuted_head(vmap["qwen_ids"])
    lut_np = build_qwen_to_student_lut(vmap)
    lut_gpu = torch.from_numpy(lut_np.astype(np.int64)).to(device)

    students: list[Qwen3Decoder] = []
    cfgs: list[Qwen3Config] = []
    opts: list[torch.optim.Optimizer] = []
    for sp in specs:
        cfg = STUDENT_PRESETS[sp.size].to_config(vocab_size=vocab_size, eos_token_id=eos_student_id)
        model = Qwen3Decoder(cfg).to(device=device, dtype=torch.float32)
        opt = make_optimizer(model, peak_lr=sp.preset_lr, weight_decay=args.weight_decay)
        students.append(model)
        cfgs.append(cfg)
        opts.append(opt)
        print(
            f"  Student {sp.export_name}: params={cfg.param_count():,} "
            f"(d={cfg.hidden_size}, L={cfg.num_hidden_layers}, H={cfg.num_attention_heads}/{cfg.num_key_value_heads}, "
            f"ff={cfg.intermediate_size}, lr={sp.preset_lr})",
            flush=True,
        )

    # Optionally compile hidden forward for speed
    teacher_hidden_fn = teacher.hidden
    student_hidden_fns = [s.hidden for s in students]
    if (args.compile or args.compile_teacher) and device.type == "cuda":
        teacher_hidden_fn = torch.compile(teacher.hidden, mode="default")
    if args.compile and device.type == "cuda":
        student_hidden_fns = [torch.compile(s.hidden, mode="default") for s in students]

    dataset = MixedTokenDataset(
        data_dir=data_dir,
        seq_len=args.seq_len,
        fresh_start_prob=args.fresh_start_prob,
        seed=args.seed,
    )
    prompt_len = dataset.prompt_len
    supervised_per_seq = args.seq_len - prompt_len
    tokens_per_step = args.batch_size * args.grad_accum * supervised_per_seq
    total_steps = max(1, math.ceil(args.tokens / tokens_per_step))
    warmup_steps = max(10, int(total_steps * args.warmup_frac))

    teacher_dir = resolve_teacher_dir()
    tk = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    val_seqs = build_val_batches(data_dir / "val" / "keyboard_val.txt", lang, tk, seq_len=args.seq_len, max_seqs=192)

    start_step = 0
    tokens_seen = 0
    history: dict[str, list[dict]] = {sp.size: [] for sp in specs}

    ckpt_path = ckpt_dir / "latest.pt"
    if args.resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        start_step = int(ck["step"])
        tokens_seen = int(ck["tokens_seen"])
        history = ck.get("history", history)
        for i, sp in enumerate(specs):
            students[i].load_state_dict(ck["models"][sp.size])
            opts[i].load_state_dict(ck["optimizers"][sp.size])
        print(f"Resumed {run_name} from step {start_step}/{total_steps} ({tokens_seen:,} tokens)", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_run_start = time.time()
    t_log_start = t_run_start
    tok_since_log = 0
    running_acc = [{"loss": 0.0, "kl": 0.0, "ce": 0.0, "top1": 0.0, "n": 0} for _ in specs]

    for step in range(start_step, total_steps):
        for i, sp in enumerate(specs):
            lr_now = cosine_lr(step, total_steps, warmup_steps, sp.preset_lr)
            for pg in opts[i].param_groups:
                pg["lr"] = lr_now
            opts[i].zero_grad(set_to_none=True)

        step_metrics = [{"loss": 0.0, "kl": 0.0, "ce": 0.0, "top1_agree": 0.0} for _ in specs]
        for _ in range(args.grad_accum):
            batch_np = dataset.sample_batch(args.batch_size)
            q_batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
            q_in = q_batch[:, :-1]
            q_tgt = q_batch[:, 1:]
            s_in = lut_gpu[q_in]
            s_tgt = lut_gpu[q_tgt]

            # Valid supervised positions: start at prompt_len - 1 (predicting first text token at index prompt_len)
            with torch.no_grad():
                h_t_all = teacher_hidden_fn(q_in)
                h_t_valid = h_t_all[:, prompt_len - 1 :, :].reshape(-1, teacher.cfg.hidden_size)

            h_s_valids: list[torch.Tensor] = []
            for idx, _ in enumerate(students):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_s_all = student_hidden_fns[idx](s_in)
                h_s_valids.append(h_s_all[:, prompt_len - 1 :, :].reshape(-1, students[idx].cfg.hidden_size))

            tgt_valid = s_tgt[:, prompt_len - 1 :].reshape(-1)

            m_list = chunked_kd_step(
                h_t_valid=h_t_valid,
                teacher_head=teacher_head,
                students=students,
                h_s_valids=h_s_valids,
                target_s_valid=tgt_valid,
                alpha_kd=args.alpha,
                chunk_tokens=args.chunk_tokens,
                grad_scale=1.0 / args.grad_accum,
            )
            for idx, m in enumerate(m_list):
                step_metrics[idx]["loss"] += m["loss"] / args.grad_accum
                step_metrics[idx]["kl"] += m["kl"] / args.grad_accum
                step_metrics[idx]["ce"] += m["ce"] / args.grad_accum
                step_metrics[idx]["top1_agree"] += m["top1_agree"] / args.grad_accum

        for idx, student in enumerate(students):
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opts[idx].step()
            running_acc[idx]["loss"] += step_metrics[idx]["loss"]
            running_acc[idx]["kl"] += step_metrics[idx]["kl"]
            running_acc[idx]["ce"] += step_metrics[idx]["ce"]
            running_acc[idx]["top1"] += step_metrics[idx]["top1_agree"]
            running_acc[idx]["n"] += 1

        tokens_seen += tokens_per_step
        tok_since_log += tokens_per_step

        is_last = step == total_steps - 1
        if (step + 1) % args.log_every == 0 or step == start_step or is_last:
            dt = max(1e-6, time.time() - t_log_start)
            tok_s = tok_since_log / dt
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            load1 = os.getloadavg()[0]
            parts = []
            for idx, sp in enumerate(specs):
                n = max(1, running_acc[idx]["n"])
                al = running_acc[idx]["loss"] / n
                akl = running_acc[idx]["kl"] / n
                ace = running_acc[idx]["ce"] / n
                at1 = running_acc[idx]["top1"] / n
                parts.append(f"{sp.size}: loss={al:.4f} kl={akl:.4f} ce={ace:.4f} t1={at1:.3f}")
                running_acc[idx] = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "top1": 0.0, "n": 0}
            print(
                f"step {step + 1:5d}/{total_steps} | tok={tokens_seen / 1e6:6.2f}M | "
                f"{tok_s / 1e3:6.1f}k tok/s | vram={vram_gb:.2f}GB | load={load1:.1f} | " + " | ".join(parts),
                flush=True,
            )
            t_log_start = time.time()
            tok_since_log = 0

        if (step + 1) % args.eval_every == 0 or is_last:
            val_res = evaluate_quick_val(teacher, teacher_head, students, val_seqs, prompt_len, lut_gpu, device)
            elapsed = time.time() - t_run_start
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            for idx, sp in enumerate(specs):
                rec = {
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "elapsed_s": round(elapsed, 1),
                    "lr": round(opts[idx].param_groups[0]["lr"], 7),
                    "train_loss": round(step_metrics[idx]["loss"], 5),
                    "train_kl": round(step_metrics[idx]["kl"], 5),
                    "train_ce": round(step_metrics[idx]["ce"], 5),
                    **val_res[idx],
                }
                history[sp.size].append(rec)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"size": sp.size, **rec}) + "\n")
                print(
                    f"  [VAL {sp.export_name} @ {tokens_seen / 1e6:.2f}M tok] "
                    f"kl={rec['val_kl']:.4f} ppl={rec['val_ppl']:.2f} (teacher={rec['val_teacher_ppl']:.2f}) "
                    f"top1={rec['val_top1_agree']:.4f} top3={rec['val_top3_agree']:.4f} vram={vram_gb:.2f}GB",
                    flush=True,
                )

        if (step + 1) % args.ckpt_every == 0 or is_last:
            torch.save(
                {
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "history": history,
                    "models": {sp.size: students[i].state_dict() for i, sp in enumerate(specs)},
                    "optimizers": {sp.size: opts[i].state_dict() for i, sp in enumerate(specs)},
                },
                ckpt_path,
            )

    total_elapsed = max(1e-6, time.time() - t_run_start)
    avg_tok_s = (tokens_seen - (start_step * tokens_per_step)) / total_elapsed
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    load_avg = list(os.getloadavg())

    save_dtype = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32
    for idx, sp in enumerate(specs):
        train_meta = {
            "export_name": sp.export_name,
            "lang": lang,
            "size": sp.size,
            "params": cfgs[idx].param_count(),
            "teacher": "Qwen/Qwen3-ASR-0.6B-hf",
            "vocab_size": vocab_size,
            "save_dtype": args.save_dtype,
            "prompt_header": manifest["prompt_text"],
            "tokens_seen": tokens_seen,
            "total_steps": total_steps,
            "elapsed_s": round(total_elapsed, 1),
            "avg_tokens_per_sec": round(avg_tok_s, 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "load_avg_at_finish": [round(x, 2) for x in load_avg],
            "hyperparams": {
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "seq_len": args.seq_len,
                "supervised_tokens_per_step": tokens_per_step,
                "alpha_kd": args.alpha,
                "peak_lr": sp.preset_lr,
                "min_lr_ratio": 0.05,
                "warmup_steps": warmup_steps,
                "weight_decay": args.weight_decay,
                "fresh_start_prob": args.fresh_start_prob,
                "seed": args.seed,
            },
            "data_mix": {
                "domain_weights": manifest["domain_weights"],
                "total_unique_train_tokens": manifest["total_train_tokens"],
                "sources": manifest["sources"],
            },
            "loss_curve": history[sp.size],
            "final_val": history[sp.size][-1] if history[sp.size] else {},
        }
        out_dir = atomic_export_handoff(
            export_name=sp.export_name,
            student=students[idx],
            cfg=cfgs[idx],
            vmap=vmap,
            train_meta=train_meta,
            save_dtype=save_dtype,
        )
        print(f"Exported {sp.export_name} -> {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Online KD trainer for lmk-tiny")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--sizes", default="10m", help="Comma-separated presets: 4m,10m,20m")
    ap.add_argument("--vocab-size", type=int, default=12288)
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--chunk-tokens", type=int, default=1024)
    ap.add_argument("--alpha", type=float, default=0.85, help="KD weight (1-alpha is CE weight)")
    ap.add_argument("--lr", type=float, default=None, help="Override peak LR for all students")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--fresh-start-prob", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--export-suffix", default="")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--save-dtype", choices=["f32", "bf16"], default="f32")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-teacher", action="store_true")
    ap.add_argument("--no-fused-teacher", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
