"""Quantising the whole decoder: RTN or layer-sequential GPTQ.

``quantize_model`` returns, per body matrix, the integer weights and f16-representable scales
(``QWeight``) plus the int8 per-row tied embedding/head. ``dequantized`` turns that into the
f32 weights the reference forward runs (exactly the values the device multiplies by).

GPTQ is sequential across *and* within layers: q/k/v are calibrated on the attention input of
the already-quantised prefix, ``o`` on the attention output computed with the quantised q/k/v,
gate/up on the MLP input after the quantised attention, ``down`` on the quantised SwiGLU output.

With ``awq`` (default ``auto``) each layer first gets AWQ per-channel scales folded into
its norms / v rows / up rows (``awq.py``; the device format is unchanged), then GPTQ runs on the
scaled weights. Layers in ``residual`` (default: the first and last 3, the most sensitive ones)
store every matrix as residual int4 (``quant.quantize_q4x2``, ~int8 precision, two LMQ4
matrices) instead of GPTQ int4; later layers are calibrated on their outputs as usual.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import torch

from . import awq as awq_mod
from .hf import Qwen3Config
from .quant import (
    dequant_q4,
    dequant_q8_rows,
    quantize_q4_gptq,
    quantize_q4_rtn,
    quantize_q4x2,
    quantize_q8_rows,
)
from .ref import NO_ACT_QUANT, Ref, rmsnorm, rope_tables

log = logging.getLogger("lmkconv.qmodel")

BODY = ("q", "k", "v", "o", "gate", "up", "down")


@dataclass
class QWeight:
    kind: str  # "q4" | "q4x2" | "q8row" | "f32" (a float tensor changed by the recipe, e.g. an AWQ-folded norm)
    q: torch.Tensor  # int8 ([2, n, k] for q4x2; f32 values for "f32")
    s: torch.Tensor | None  # f32 (f16-representable): [n, k/group] for q4 ([2, ...] for q4x2), [n] for q8row

    def dequant(self) -> torch.Tensor:
        if self.kind == "f32":
            return self.q
        assert self.s is not None
        if self.kind == "q4x2":
            return dequant_q4(self.q[0], self.s[0]) + dequant_q4(self.q[1], self.s[1])
        return dequant_q4(self.q, self.s) if self.kind == "q4" else dequant_q8_rows(self.q, self.s)


@dataclass
class QuantSpec:
    group: int = 32
    search: bool = True
    gptq: bool = True
    head: str = "q8row"  # "q8row" | "q4"
    damp: float = 0.01
    awq: str = "auto"  # "off" | "auto" (alpha searched per input) | fixed alpha, e.g. "0.5"
    residual: tuple[int, ...] = ()  # layers stored as residual int4 (q4x2)

    def tag(self) -> str:
        m = "gptq" if self.gptq else "rtn"
        a = "" if self.awq == "off" else f"-awq{self.awq}"
        r = f"-res{','.join(map(str, self.residual))}" if self.residual else ""
        return f"int4g{self.group}{'s' if self.search else ''}-{m}{a}{r}-head{self.head}"


def parse_layers(spec: str, layers: int) -> tuple[int, ...]:
    """``"F:L"`` = the first F and the last L layers, or a comma list of indices, or ``""``."""
    spec = spec.strip()
    if not spec:
        return ()
    if ":" in spec:
        f, last = (int(x) for x in spec.split(":"))
        out = set(range(f)) | set(range(layers - last, layers))
    else:
        out = {int(x) for x in spec.split(",")}
    if any(not 0 <= i < layers for i in out):
        raise ValueError(f"layer out of range in {spec!r}")
    return tuple(sorted(out))


class _Hess:
    def __init__(self) -> None:
        self.h: torch.Tensor | None = None
        self.n = 0

    def add(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        h = x.T @ x
        self.h = h if self.h is None else self.h + h
        self.n += x.shape[0]

    def mean(self) -> torch.Tensor:
        assert self.h is not None
        return self.h / self.n


def _q_body(
    w: torch.Tensor, spec: QuantSpec, hess: _Hess | None, device: str = "cuda", residual: bool = False
) -> QWeight:
    w = w.to(device)
    if residual:
        q, s = quantize_q4x2(w, spec.group, spec.search)
        return QWeight("q4x2", q, s)
    if spec.gptq and hess is not None:
        q, s = quantize_q4_gptq(w, hess.mean(), spec.group, spec.search, damp=spec.damp)
    else:
        q, s = quantize_q4_rtn(w, spec.group, spec.search)
    return QWeight("q4", q, s)


def quantize_head(embed: torch.Tensor, spec: QuantSpec, device: str = "cuda") -> QWeight:
    embed = embed.to(device)
    if spec.head == "q8row":
        q, s = quantize_q8_rows(embed)
        return QWeight("q8row", q, s)
    q, s = quantize_q4_rtn(embed, spec.group, spec.search)
    return QWeight("q4", q, s)


@torch.no_grad()
def quantize_model(
    cfg: Qwen3Config,
    w: dict[str, torch.Tensor],
    spec: QuantSpec,
    calib: list[list[int]] | None = None,
    batch: int = 16,
    device: str = "cuda",
) -> dict[str, QWeight]:
    """Quantised body + head (on ``device``). ``w`` holds f32 tensors (any device)."""
    out: dict[str, QWeight] = {"embed": quantize_head(w["embed"], spec, device)}
    if not spec.gptq and spec.awq == "off":
        for i in range(cfg.layers):
            for m in BODY:
                qw = _q_body(w[f"l{i}.{m}"], spec, None, device, i in spec.residual)
                out[f"l{i}.{m}"] = QWeight(qw.kind, qw.q.cpu(), qw.s.cpu())
        e = out["embed"]
        out["embed"] = QWeight(e.kind, e.q.cpu(), e.s.cpu())
        return out
    if not calib:
        raise ValueError("GPTQ / AWQ need calibration documents")
    dev = torch.device(device)
    t0 = time.time()
    # one layer's weights on the device at a time (peak ~1 GB): the working dict holds the
    # current layer (originals, replaced by their dequantised versions as we go). Calibration
    # documents are batched by length (``mix`` has two lengths).
    emb = out["embed"].dequant()
    by_len: dict[int, list[list[int]]] = {}
    for d in calib:
        by_len.setdefault(len(d), []).append(d)
    hs: list[torch.Tensor] = []
    rope: list[tuple[torch.Tensor, torch.Tensor]] = []
    for T, docs in sorted(by_len.items()):
        cs = rope_tables(cfg, torch.arange(T, device=dev))
        ids = torch.tensor(docs, device=dev)
        for b in range(0, len(ids), batch):
            hs.append(emb[ids[b : b + batch]])
            rope.append(cs)
    del emb
    for i in range(cfg.layers):
        work = {k: v.to(dev) for k, v in w.items() if k.startswith(f"l{i}.")}
        if spec.awq != "off":
            chunks = [(h, c, s) for h, (c, s) in zip(hs, rope, strict=True)]
            info = awq_mod.scale_layer(cfg, i, work, chunks, spec.awq, spec.group)
            out[f"l{i}.attn_norm"] = QWeight("f32", work[f"l{i}.attn_norm"].cpu(), None)
            out[f"l{i}.mlp_norm"] = QWeight("f32", work[f"l{i}.mlp_norm"].cpu(), None)
            log.debug("AWQ layer %d scale ranges %s", i, info)
        ref = Ref(cfg, work, NO_ACT_QUANT)
        # q/k/v
        hq = _Hess()
        for h in hs:
            hq.add(rmsnorm(h, work[f"l{i}.attn_norm"], cfg.rms_eps))
        res = i in spec.residual
        for m in ("q", "k", "v"):
            out[f"l{i}.{m}"] = _q_body(work[f"l{i}.{m}"], spec, hq, device, res)
            work[f"l{i}.{m}"] = out[f"l{i}.{m}"].dequant()
        del hq
        # o (attention output with the quantised q/k/v)
        ho = _Hess()
        for h, (cos, sin) in zip(hs, rope, strict=True):
            ref.attn(i, h, cos, sin, rec=lambda k, x, ho=ho: ho.add(x) if k == "o" else None)
        out[f"l{i}.o"] = _q_body(work[f"l{i}.o"], spec, ho, device, res)
        work[f"l{i}.o"] = out[f"l{i}.o"].dequant()
        del ho
        hs = [h + ref.attn(i, h, cos, sin) for h, (cos, sin) in zip(hs, rope, strict=True)]
        # gate / up
        hg = _Hess()
        for h in hs:
            hg.add(rmsnorm(h, work[f"l{i}.mlp_norm"], cfg.rms_eps))
        for m in ("gate", "up"):
            out[f"l{i}.{m}"] = _q_body(work[f"l{i}.{m}"], spec, hg, device, res)
            work[f"l{i}.{m}"] = out[f"l{i}.{m}"].dequant()
        del hg
        hd = _Hess()
        for h in hs:
            ref.mlp(i, h, rec=lambda k, x, hd=hd: hd.add(x) if k == "down" else None)
        out[f"l{i}.down"] = _q_body(work[f"l{i}.down"], spec, hd, device, res)
        work[f"l{i}.down"] = out[f"l{i}.down"].dequant()
        del hd
        hs = [h + ref.mlp(i, h) for h in hs]
        for m in BODY:
            qw = out[f"l{i}.{m}"]
            out[f"l{i}.{m}"] = QWeight(qw.kind, qw.q.cpu(), qw.s.cpu() if qw.s is not None else None)
        del work, ref
        log.info("GPTQ layer %d done (%.1f s)", i, time.time() - t0)
    e = out["embed"]
    out["embed"] = QWeight(e.kind, e.q.cpu(), e.s.cpu())
    return out


def dequantized(w: dict[str, torch.Tensor], qw: dict[str, QWeight], device: str = "cuda") -> dict[str, torch.Tensor]:
    """f32 weights of the quantised model (norms unchanged; head = dequantised embedding)."""
    out = {k: v.to(device) for k, v in w.items() if k not in qw and k != "head"}
    for k, v in qw.items():
        out[k] = v.dequant().to(device)
    out["head"] = out["embed"]
    return out
