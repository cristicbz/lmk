"""Weight quantisers producing exactly what the device stores.

* int4, group-wise symmetric (Q4_0 grid): per group of ``g`` input
  columns one scale ``s`` (stored f16) and ``q in [-8, 7]`` with ``w ~ s*q``. The signed
  largest-magnitude weight maps to -8 (all 16 levels used). Optional per-group clip search
  over ``SEARCH_GRID`` (minimum squared error) and GPTQ (calibration-Hessian error
  compensation, offline only: the device format is unchanged).
* int8 per output row (embedding / tied head): ``s = absmax/127`` (stored f32... as f16-rounded
  value), ``q in [-127, 127]``.
* residual int4 ("q4x2"): ``w ~ s1*q1 + s2*q2``, both terms on the int4 group grid
  (round-to-nearest + clip search), the second one quantising the first one's error: int8-like
  precision stored as two LMQ4 matrices (``<name>`` + ``<name>.lo``) that the runtime's int4
  kernels multiply and add.

All functions take/return torch tensors (CPU or CUDA) in float32; ``q`` as int8, scales as
float32 holding f16-representable values (the container stores them as f16).
"""

from __future__ import annotations

import torch

SEARCH_GRID = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)


def f16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).float()


def _q4_scale(wg: torch.Tensor, f: float) -> torch.Tensor:
    """Scale per group (last dim) mapping the signed peak (times f) to -8; f16-rounded, != 0."""
    peak = wg.gather(-1, wg.abs().argmax(-1, keepdim=True))
    s = f16_round(peak * f / -8.0)
    return torch.where(s == 0, torch.ones_like(s), s)


def q4_round(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.round(w / s).clamp(-8, 7)


def q4_params(wg: torch.Tensor, search: bool) -> torch.Tensor:
    """Scale [..., 1] for groups wg [..., g] (optionally the best clip factor)."""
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


def quantize_q4_rtn(w: torch.Tensor, group: int, search: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest int4: returns (q int8 [n, k], scales f32 [n, k/group])."""
    n, k = w.shape
    if k % group:
        raise ValueError(f"k={k} not a multiple of group={group}")
    wg = w.float().reshape(n, k // group, group)
    s = q4_params(wg, search)
    q = q4_round(wg, s)
    return q.reshape(n, k).to(torch.int8), s.reshape(n, k // group)


def quantize_q4_gptq(
    w: torch.Tensor,
    h: torch.Tensor,
    group: int,
    search: bool = True,
    blocksize: int = 128,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ (Frantar et al. 2022) on the int4 group grid with Hessian ``h = E[x x^T]``
    [k, k]. Group scales are chosen (RTN/clip search) from the error-updated weights when the
    group starts. Returns (q int8 [n, k], scales f32 [n, k/group])."""
    W = w.float().clone()
    n, k = W.shape
    blocksize = max(blocksize, group)
    if blocksize % group or k % group:
        raise ValueError("group must divide the block size and k")
    H = h.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H.diagonal().add_(damp * torch.mean(torch.diag(H)))
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    Q = torch.zeros(n, k, dtype=torch.float32, device=W.device)
    S = torch.zeros(n, k // group, dtype=torch.float32, device=W.device)
    for i1 in range(0, k, blocksize):
        i2 = min(i1 + blocksize, k)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            c = i1 + i
            if c % group == 0:
                s = q4_params(W1[:, i : i + group], search)  # [n, 1]
                S[:, c // group] = s[:, 0]
            col = W1[:, i : i + 1]
            q = q4_round(col, s)
            Q[:, c] = q[:, 0]
            err = (col - q * s) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i : i + 1, i:]
            E1[:, i : i + 1] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q.to(torch.int8), S


def quantize_q4x2(w: torch.Tensor, group: int, search: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual int4: (q int8 [2, n, k], scales f32 [2, n, k/group]); ``w ~ dequant(q[0], s[0]) +
    dequant(q[1], s[1])``."""
    q1, s1 = quantize_q4_rtn(w, group, search)
    q2, s2 = quantize_q4_rtn(w.float() - dequant_q4(q1, s1), group, search)
    return torch.stack([q1, q2]), torch.stack([s1, s2])


def dequant_q4(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    g = k // s.shape[1]
    return (q.float().reshape(n, -1, g) * s.unsqueeze(-1)).reshape(n, k)


def quantize_q8_rows(w: torch.Tensor, f16_scales: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """int8 per row: (q int8 [n, k], scales f32 [n])."""
    w = w.float()
    amax = w.abs().amax(-1)
    s = f16_round(amax / 127.0) if f16_scales else (amax / 127.0)
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round(w / s.unsqueeze(-1)).clamp(-127, 127)
    return q.to(torch.int8), s


def dequant_q8_rows(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.float() * s.unsqueeze(-1)


def quant_acts(x: torch.Tensor, group: int, bits: int = 8) -> torch.Tensor:
    """Dynamic symmetric activation fake-quant, exactly as the device: per (row, group)
    ``inv = qmax/amax``, ``q = round_half_even(x*inv)``, ``x' = q * (amax/qmax)``.
    ``group = 0``: one scale per row."""
    qmax = float(2 ** (bits - 1) - 1)
    shape = x.shape
    xr = x.float().reshape(-1, shape[-1])
    if group:
        xr = xr.reshape(xr.shape[0], -1, group)
    else:
        xr = xr.unsqueeze(1)
    amax = xr.abs().amax(-1, keepdim=True)
    inv = torch.where(amax > 0, qmax / amax, torch.zeros_like(amax))
    scale = amax / qmax
    q = torch.round(xr * inv).clamp(-qmax, qmax)
    return (q * scale).reshape(shape)
