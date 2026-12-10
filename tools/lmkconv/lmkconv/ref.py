"""Reference Qwen3 decoder forward in PyTorch (float32), mirroring the on-device math.

Weights come as canonical-name tensors (see ``hf.load_decoder``), either the original bf16
values or the dequantised int4/int8 values of a converted model. Options emulate the device's
dynamic activation quantisation (int8, one scale per (row, group) of every matmul input).

``Ref.forward`` is a plain full-sequence causal forward; ``Ref.layer`` exposes one decoder
layer so GPTQ can calibrate layer by layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .hf import Qwen3Config
from .quant import quant_acts


@dataclass
class ActQuant:
    group: int = 32  # 0 = per row, -1 = off
    head_group: int = -1  # -1 = off (float head input), 0 = per row, >0 = per group
    head_bits: int = 8

    def body(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.group < 0 else quant_acts(x, self.group)

    def head(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.head_group < 0 else quant_acts(x, self.head_group, self.head_bits)


NO_ACT_QUANT = ActQuant(group=-1, head_group=-1)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_tables(cfg: Qwen3Config, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = cfg.head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64, device=pos.device) / d))
    f = pos.double()[:, None] * inv[None, :]
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().float(), emb.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., T, D] (rotate-half pairing: i <-> i + D/2)."""
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos + rot * sin


class Ref:
    def __init__(self, cfg: Qwen3Config, w: dict[str, torch.Tensor], aq: ActQuant = NO_ACT_QUANT, kv_f16: bool = False):
        self.cfg = cfg
        self.w = w
        self.aq = aq
        self.kv_f16 = kv_f16  # round K (after norm + RoPE) and V to f16, as the device stores them

    def mm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self.aq.body(x) @ self.w[name].T

    def attn(self, i: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rec=None) -> torch.Tensor:
        cfg = self.cfg
        b, t, _ = h.shape
        x = rmsnorm(h, self.w[f"l{i}.attn_norm"], cfg.rms_eps)
        if rec:
            rec("qkv", x)
        q = self.mm(x, f"l{i}.q").view(b, t, cfg.heads, cfg.head_dim)
        k = self.mm(x, f"l{i}.k").view(b, t, cfg.kv_heads, cfg.head_dim)
        v = self.mm(x, f"l{i}.v").view(b, t, cfg.kv_heads, cfg.head_dim)
        q = rmsnorm(q, self.w[f"l{i}.q_norm"], cfg.rms_eps).transpose(1, 2)
        k = rmsnorm(k, self.w[f"l{i}.k_norm"], cfg.rms_eps).transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.kv_f16:
            k = k.half().float()
            v = v.half().float()
        rep = cfg.heads // cfg.kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(b, t, cfg.q_dim)
        if rec:
            rec("o", o)
        return self.mm(o, f"l{i}.o")

    def mlp(self, i: int, h: torch.Tensor, rec=None) -> torch.Tensor:
        x = rmsnorm(h, self.w[f"l{i}.mlp_norm"], self.cfg.rms_eps)
        if rec:
            rec("gate_up", x)
        a = torch.nn.functional.silu(self.mm(x, f"l{i}.gate")) * self.mm(x, f"l{i}.up")
        if rec:
            rec("down", a)
        return self.mm(a, f"l{i}.down")

    def layer(self, i: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rec=None) -> torch.Tensor:
        h = h + self.attn(i, h, cos, sin, rec)
        return h + self.mlp(i, h, rec)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.w["embed"][ids]

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Final-normed hidden states [B, T, H] for token ids [B, T] (positions 0..T)."""
        t = ids.shape[1]
        cos, sin = rope_tables(self.cfg, torch.arange(t, device=ids.device))
        h = self.embed(ids)
        for i in range(self.cfg.layers):
            h = self.layer(i, h, cos, sin)
        return rmsnorm(h, self.w["norm"], self.cfg.rms_eps)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.aq.head(h) @ self.w["head"].T

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.hidden(ids))


def to_torch(w: dict, device: str) -> dict[str, torch.Tensor]:
    out = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in w.items()}
    if "head" not in out:
        out["head"] = out["embed"]
    return out
