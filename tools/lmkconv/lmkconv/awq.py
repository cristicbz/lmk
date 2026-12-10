"""AWQ-style per-channel scaling (Lin et al. 2023), folded offline so the device format and the
runtime are unchanged.

For each of a layer's four matmul inputs ``x`` a per-channel scale ``s`` multiplies the weight
columns and divides the input: ``(x / s) (W diag(s))^T = x W^T``. ``1 / s`` is folded into
whatever produces ``x``:

* q/k/v input: the ``attn_norm`` weight;
* gate/up input: the ``mlp_norm`` weight;
* down input (``silu(gate) * up``): the ``up`` rows;
* o input (attention output): the ``v`` rows. The o input has one channel per q head x dim,
  produced by the v head of its GQA group, so one scale per v channel is shared by the q heads
  of the group.

``s = mean|x|^alpha``, normalised to ``sqrt(max * min) = 1``; ``alpha`` is a fixed value or
searched on ``GRID`` per input to minimise the round-to-nearest int4 output error of the
matrices that read ``x`` (a cheap proxy; GPTQ runs on the scaled weights afterwards). The
statistics come from the float layer applied to the already-quantised prefix (as GPTQ's).
"""

from __future__ import annotations

import math

import torch

from .hf import Qwen3Config
from .quant import dequant_q4, quantize_q4_rtn
from .ref import Ref

GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


class _Stats:
    """Mean |x| per channel + a row sample (<= ~4k rows) of one matmul input."""

    def __init__(self) -> None:
        self.s: torch.Tensor | None = None
        self.n = 0
        self.xs: list[torch.Tensor] = []

    def add(self, x: torch.Tensor, keep: int = 4096) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        a = x.abs().sum(0)
        self.s = a if self.s is None else self.s + a
        self.n += x.shape[0]
        if sum(t.shape[0] for t in self.xs) < keep:
            self.xs.append(x[:: max(1, x.shape[0] // 512)])

    def mean(self) -> torch.Tensor:
        assert self.s is not None
        return self.s / self.n

    def sample(self) -> torch.Tensor:
        return torch.cat(self.xs)


def _norm_scale(xmean: torch.Tensor, alpha: float) -> torch.Tensor:
    s = xmean.clamp(min=1e-5) ** alpha
    return s / (s.max() * s.min()).sqrt()


def search_scale(
    x: torch.Tensor,
    xmean: torch.Tensor,
    ws: list[torch.Tensor],
    alpha: str,
    group: int,
    expand=None,
) -> torch.Tensor:
    """Scale minimising sum_w ||(x / S) Q(W diag(S))^T - x W^T||^2 (S = expand(s) or s)."""
    alphas = GRID if alpha == "auto" else (float(alpha),)
    ref = [x @ w.T for w in ws]
    best, best_s = math.inf, torch.ones_like(xmean)
    for a in alphas:
        s = _norm_scale(xmean, a)
        full = expand(s) if expand is not None else s
        err = 0.0
        for w, y in zip(ws, ref, strict=True):
            q, sc = quantize_q4_rtn(w * full[None, :], group, True)
            err += float(((x / full[None, :]) @ dequant_q4(q, sc).T - y).pow(2).sum())
        if err < best:
            best, best_s = err, s
    return best_s


@torch.no_grad()
def scale_layer(cfg: Qwen3Config, i: int, work: dict[str, torch.Tensor], chunks, alpha: str, group: int) -> dict:
    """Search and fold the four AWQ scales of layer ``i`` into ``work`` (in place).
    ``chunks``: list of (hidden [B, T, H], cos, sin) entering the layer. Returns the chosen
    scales' ranges (for logging)."""
    ref = Ref(cfg, work)
    st = {k: _Stats() for k in ("qkv", "o", "gate_up", "down")}
    for h, cos, sin in chunks:
        a = ref.attn(i, h, cos, sin, rec=lambda k, x: st[k].add(x))
        ref.mlp(i, h + a, rec=lambda k, x: st[k].add(x))
    p = f"l{i}."
    info = {}
    s = search_scale(st["qkv"].sample(), st["qkv"].mean(), [work[p + m] for m in ("q", "k", "v")], alpha, group)
    for m in ("q", "k", "v"):
        work[p + m] = work[p + m] * s[None, :]
    work[p + "attn_norm"] = work[p + "attn_norm"] / s
    info["qkv"] = s
    s = search_scale(st["gate_up"].sample(), st["gate_up"].mean(), [work[p + "gate"], work[p + "up"]], alpha, group)
    for m in ("gate", "up"):
        work[p + m] = work[p + m] * s[None, :]
    work[p + "mlp_norm"] = work[p + "mlp_norm"] / s
    info["gate_up"] = s
    s = search_scale(st["down"].sample(), st["down"].mean(), [work[p + "down"]], alpha, group)
    work[p + "down"] = work[p + "down"] * s[None, :]
    work[p + "up"] = work[p + "up"] / s[:, None]
    info["down"] = s
    rep = cfg.heads // cfg.kv_heads

    def expand(sv: torch.Tensor) -> torch.Tensor:
        return sv.reshape(cfg.kv_heads, 1, cfg.head_dim).expand(-1, rep, -1).reshape(-1)

    xm = st["o"].mean().reshape(cfg.kv_heads, rep, cfg.head_dim).mean(1).reshape(-1)
    s = search_scale(st["o"].sample(), xm, [work[p + "o"]], alpha, group, expand)
    work[p + "o"] = work[p + "o"] * expand(s)[None, :]
    work[p + "v"] = work[p + "v"] / s[:, None]
    info["o"] = s
    return {k: (float(v.min()), float(v.max())) for k, v in info.items()}
