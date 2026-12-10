"""Simulated weight & activation quantisation matching lmk-kernels / lmkconv bit-for-bit."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Qwen3Config
from .model import Qwen3Decoder, apply_rope, load_student, precompute_rope, rmsnorm

SEARCH_GRID = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)


def f16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).float()


def _q4_scale(wg: torch.Tensor, f: float) -> torch.Tensor:
    peak = wg.gather(-1, wg.abs().argmax(-1, keepdim=True))
    s = f16_round(peak * f / -8.0)
    return torch.where(s == 0, torch.ones_like(s), s)


def q4_round(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.round(w / s).clamp(-8, 7)


def q4_params(wg: torch.Tensor, search: bool = True) -> torch.Tensor:
    s = _q4_scale(wg, 1.0)
    if not search:
        return s
    best = ((q4_round(wg, s) * s - wg) ** 2).sum(-1, keepdim=True)
    for f in SEARCH_GRID[1:]:
        s2 = _q4_scale(wg, f)
        err = ((q4_round(wg, s2) * s2 - wg) ** 2).sum(-1, keepdim=True)
        better = err < best
        s = torch.where(better, s2, s)
        best = torch.where(better, err, best)
    return s


def quant_dequant_q4_rtn(w: torch.Tensor, group: int = 32, search: bool = True) -> torch.Tensor:
    n, k = w.shape
    if k % group != 0:
        raise ValueError(f"k={k} not divisible by group={group}")
    wg = w.float().reshape(n, k // group, group)
    s = q4_params(wg, search=search)
    q = q4_round(wg, s)
    return (q * s).reshape(n, k)


def quant_dequant_q4x2(w: torch.Tensor, group: int = 32, search: bool = True) -> torch.Tensor:
    """Residual int4 (W_hi + W_lo), matching lmkconv/quant.py quantize_q4x2."""
    w1 = quant_dequant_q4_rtn(w, group=group, search=search)
    w2 = quant_dequant_q4_rtn(w.float() - w1, group=group, search=search)
    return w1 + w2


def quant_dequant_q8_rows(w: torch.Tensor, f16_scale: bool = True) -> torch.Tensor:
    """Per-output-row symmetric int8 (Q8Rows in lmk-kernels/q8.rs)."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s = amax / 127.0
    if f16_scale:
        s = f16_round(s)
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round(wf / s).clamp(-127, 127)
    return q * s


def quant_dequant_q8_group(w: torch.Tensor, group: int = 32, f16_scale: bool = True) -> torch.Tensor:
    """Per-group symmetric int8."""
    n, k = w.shape
    if k % group != 0:
        raise ValueError(f"k={k} not divisible by group={group}")
    wg = w.float().reshape(n, k // group, group)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    s = amax / 127.0
    if f16_scale:
        s = f16_round(s)
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round(wg / s).clamp(-127, 127)
    return (q * s).reshape(n, k)


def quant_acts(x: torch.Tensor, group: int, bits: int = 8) -> torch.Tensor:
    """Dynamic symmetric activation fake-quant (mirrors lmkconv/quant.py & lmk-kernels/acts.rs)."""
    if group < 0:
        return x
    qmax = float(2 ** (bits - 1) - 1)
    shape = x.shape
    xr = x.float().reshape(-1, shape[-1])
    if group > 0:
        xr = xr.reshape(xr.shape[0], -1, group)
    else:
        xr = xr.unsqueeze(1)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(amax > 0, qmax / amax, torch.zeros_like(amax))
    scale = amax / qmax
    q = torch.round(xr * inv).clamp(-qmax, qmax)
    return (q * scale).reshape(shape)


@dataclass(frozen=True)
class QuantRecipe:
    name: str
    body: str  # "f32" | "bf16" | "q8_rows" | "q8_g32" | "q4_g32" | "q4x2_g32" | "q4_g32_edge_res"
    embed: str  # "f32" | "bf16" | "q8_rows"
    act_group: int  # -1 = off, 0 = per-row int8, 32 = per-32-group int8
    head_act_group: int  # -1 = off, 0 = per-row int8
    kv_f16: bool = False


STANDARD_RECIPES: list[QuantRecipe] = [
    QuantRecipe("f32", body="f32", embed="f32", act_group=-1, head_act_group=-1, kv_f16=False),
    QuantRecipe("bf16", body="bf16", embed="bf16", act_group=-1, head_act_group=-1, kv_f16=False),
    QuantRecipe("q8_rows_wonly", body="q8_rows", embed="q8_rows", act_group=-1, head_act_group=-1, kv_f16=False),
    QuantRecipe("q8_rows_a8", body="q8_rows", embed="q8_rows", act_group=0, head_act_group=0, kv_f16=True),
    QuantRecipe("q8_g32_a8", body="q8_g32", embed="q8_rows", act_group=32, head_act_group=0, kv_f16=True),
    QuantRecipe("q4x2_g32_a8", body="q4x2_g32", embed="q8_rows", act_group=32, head_act_group=0, kv_f16=True),
    QuantRecipe(
        "q4_g32_edge_res_a8", body="q4_g32_edge_res", embed="q8_rows", act_group=32, head_act_group=0, kv_f16=True
    ),
    QuantRecipe("q4_g32_rtn_a8", body="q4_g32", embed="q8_rows", act_group=32, head_act_group=0, kv_f16=True),
]


def estimate_packed_bytes(cfg: Qwen3Config, recipe: QuantRecipe) -> int:
    """Estimate packed weight bytes in lmk-model format (LMQ4/Q8Rows/f32 norms)."""
    norms_bytes = (cfg.hidden_size + cfg.num_hidden_layers * (2 * cfg.hidden_size + 2 * cfg.head_dim)) * 4

    def embed_bytes() -> int:
        if recipe.embed == "f32":
            return cfg.vocab_size * cfg.hidden_size * 4
        if recipe.embed == "bf16":
            return cfg.vocab_size * cfg.hidden_size * 2
        # Q8Rows: 1 byte/weight + 4-byte f32 row scale
        return cfg.vocab_size * (cfg.hidden_size + 4)

    def mat_bytes(n: int, k: int, mode: str) -> int:
        if mode == "f32":
            return n * k * 4
        if mode == "bf16":
            return n * k * 2
        if mode == "q8_rows":
            return n * (k + 4)
        if mode == "q8_g32":
            return n * k + n * (k // 32) * 2
        if mode == "q4_g32":
            return (n * k) // 2 + n * (k // 32) * 2
        if mode == "q4x2_g32":
            return 2 * ((n * k) // 2 + n * (k // 32) * 2)
        raise ValueError(mode)

    body = 0
    for i in range(cfg.num_hidden_layers):
        if recipe.body == "q4_g32_edge_res":
            m = "q4x2_g32" if (i == 0 or i == cfg.num_hidden_layers - 1) else "q4_g32"
        else:
            m = recipe.body
        body += mat_bytes(cfg.q_dim + 2 * cfg.kv_dim, cfg.hidden_size, m)
        body += mat_bytes(cfg.hidden_size, cfg.q_dim, m)
        body += mat_bytes(2 * cfg.intermediate_size, cfg.hidden_size, m)
        body += mat_bytes(cfg.hidden_size, cfg.intermediate_size, m)

    return norms_bytes + embed_bytes() + body


def _quant_matrix(w: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "f32":
        return w.float()
    if mode == "bf16":
        return w.to(torch.bfloat16).float()
    if mode == "q8_rows":
        return quant_dequant_q8_rows(w, f16_scale=True)
    if mode == "q8_g32":
        return quant_dequant_q8_group(w, group=32, f16_scale=True)
    if mode == "q4_g32":
        return quant_dequant_q4_rtn(w, group=32, search=True)
    if mode == "q4x2_g32":
        return quant_dequant_q4x2(w, group=32, search=True)
    raise ValueError(f"Unknown quant mode: {mode}")


class SimQuantDecoder:
    """Reference float32 forward with simulated weight + dynamic int8 activation quantisation."""

    def __init__(self, base: Qwen3Decoder, recipe: QuantRecipe) -> None:
        self.cfg = base.cfg
        self.recipe = recipe
        self.device = next(base.parameters()).device
        self.w: dict[str, torch.Tensor] = {}

        with torch.no_grad():
            self.w["embed"] = _quant_matrix(base.model.embed_tokens.weight, recipe.embed)
            self.w["norm"] = base.model.norm.weight.float()
            for i, layer in enumerate(base.model.layers):
                if recipe.body == "q4_g32_edge_res":
                    bm = "q4x2_g32" if (i == 0 or i == self.cfg.num_hidden_layers - 1) else "q4_g32"
                else:
                    bm = recipe.body
                self.w[f"l{i}.attn_norm"] = layer.input_layernorm.weight.float()
                self.w[f"l{i}.mlp_norm"] = layer.post_attention_layernorm.weight.float()
                self.w[f"l{i}.q_norm"] = layer.self_attn.q_norm.weight.float()
                self.w[f"l{i}.k_norm"] = layer.self_attn.k_norm.weight.float()
                self.w[f"l{i}.q"] = _quant_matrix(layer.self_attn.q_proj.weight, bm)
                self.w[f"l{i}.k"] = _quant_matrix(layer.self_attn.k_proj.weight, bm)
                self.w[f"l{i}.v"] = _quant_matrix(layer.self_attn.v_proj.weight, bm)
                self.w[f"l{i}.o"] = _quant_matrix(layer.self_attn.o_proj.weight, bm)
                self.w[f"l{i}.gate"] = _quant_matrix(layer.mlp.gate_proj.weight, bm)
                self.w[f"l{i}.up"] = _quant_matrix(layer.mlp.up_proj.weight, bm)
                self.w[f"l{i}.down"] = _quant_matrix(layer.mlp.down_proj.weight, bm)

        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None

    def _get_rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cos is None or self._rope_cos.shape[2] < seq_len:
            alloc = max(seq_len, 512)
            c, s = precompute_rope(self.cfg.head_dim, alloc, self.cfg.rope_theta, self.device)
            self._rope_cos = c[None, None, :, :].contiguous()
            self._rope_sin = s[None, None, :, :].contiguous()
        return self._rope_cos[:, :, :seq_len, :], self._rope_sin[:, :, :seq_len, :]

    def _mm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        xq = quant_acts(x, self.recipe.act_group)
        return F.linear(xq, self.w[name])

    @torch.no_grad()
    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        b, t = input_ids.shape
        cos, sin = self._get_rope(t)
        h = self.w["embed"][input_ids]
        rep = cfg.num_attention_heads // cfg.num_key_value_heads

        for i in range(cfg.num_hidden_layers):
            x = rmsnorm(h, self.w[f"l{i}.attn_norm"], cfg.rms_norm_eps)
            q = self._mm(x, f"l{i}.q").view(b, t, cfg.num_attention_heads, cfg.head_dim)
            k = self._mm(x, f"l{i}.k").view(b, t, cfg.num_key_value_heads, cfg.head_dim)
            v = self._mm(x, f"l{i}.v").view(b, t, cfg.num_key_value_heads, cfg.head_dim)
            q = rmsnorm(q, self.w[f"l{i}.q_norm"], cfg.rms_norm_eps).transpose(1, 2)
            k = rmsnorm(k, self.w[f"l{i}.k_norm"], cfg.rms_norm_eps).transpose(1, 2)
            v = v.transpose(1, 2)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            if self.recipe.kv_f16:
                k = k.half().float()
                v = v.half().float()
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            o = o.transpose(1, 2).reshape(b, t, cfg.q_dim)
            h = h + self._mm(o, f"l{i}.o")

            xm = rmsnorm(h, self.w[f"l{i}.mlp_norm"], cfg.rms_norm_eps)
            a = F.silu(self._mm(xm, f"l{i}.gate")) * self._mm(xm, f"l{i}.up")
            h = h + self._mm(a, f"l{i}.down")

        return rmsnorm(h, self.w["norm"], cfg.rms_norm_eps)

    @torch.no_grad()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        hq = quant_acts(hidden, self.recipe.head_act_group)
        return F.linear(hq, self.w["embed"])

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.hidden(input_ids))


def main() -> None:
    from .eval_metrics import evaluate_model_suite

    ap = argparse.ArgumentParser(description="Run simulated quantisation ablation on a trained student")
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument(
        "--recipes", default="f32,bf16,q8_rows_wonly,q8_rows_a8,q8_g32_a8,q4x2_g32_a8,q4_g32_edge_res_a8,q4_g32_rtn_a8"
    )
    ap.add_argument("--max-val-lines", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, vmap = load_student(args.model_dir, device=device, dtype=torch.float32)
    recipe_map = {r.name: r for r in STANDARD_RECIPES}
    wanted = [recipe_map[n.strip()] for n in args.recipes.split(",") if n.strip()]

    results = evaluate_model_suite(
        model_dir=args.model_dir,
        recipes=wanted,
        max_val_lines=args.max_val_lines,
        device=device,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
