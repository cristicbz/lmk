"""Quantization recipe tests: AWQ folding, residual int4, layer selection, container version 2, and
the parity loader (tiny random model, CPU; no download needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lmkconv import awq, container
from lmkconv.calib import calibration_short
from lmkconv.hf import Qwen3Config
from lmkconv.parity import load_container
from lmkconv.qmodel import BODY, QuantSpec, dequantized, parse_layers, quantize_model
from lmkconv.quant import dequant_q4, quantize_q4_rtn, quantize_q4x2
from lmkconv.ref import Ref, rope_tables

CFG = Qwen3Config(
    vocab_size=200,
    hidden=64,
    layers=3,
    heads=4,
    kv_heads=2,
    head_dim=32,
    intermediate=96,
    rms_eps=1e-6,
    rope_theta=1e6,
    tie_embeddings=True,
    eos_token_id=0,
)
IDS = torch.tensor([[1, 5, 9, 150, 7, 3, 3, 99, 42, 11]])


def weights(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    c = CFG

    def r(*shape: int, scale: float = 0.1) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * scale

    w = {"embed": r(c.vocab_size, c.hidden, scale=1.0), "norm": 1 + r(c.hidden, scale=0.3)}
    for i in range(c.layers):
        w[f"l{i}.attn_norm"] = 1 + r(c.hidden, scale=0.3)
        w[f"l{i}.mlp_norm"] = 1 + r(c.hidden, scale=0.3)
        w[f"l{i}.q_norm"] = 1 + r(c.head_dim)
        w[f"l{i}.k_norm"] = 1 + r(c.head_dim)
        w[f"l{i}.q"] = r(c.q_dim, c.hidden)
        w[f"l{i}.k"] = r(c.kv_dim, c.hidden)
        w[f"l{i}.v"] = r(c.kv_dim, c.hidden)
        w[f"l{i}.o"] = r(c.hidden, c.q_dim)
        w[f"l{i}.gate"] = r(c.intermediate, c.hidden)
        w[f"l{i}.up"] = r(c.intermediate, c.hidden)
        w[f"l{i}.down"] = r(c.hidden, c.intermediate)
    w["head"] = w["embed"]
    return w


def test_parse_layers() -> None:
    assert parse_layers("3:3", 28) == (0, 1, 2, 25, 26, 27)
    assert parse_layers("0,27", 28) == (0, 27)
    assert parse_layers("", 28) == ()
    with pytest.raises(ValueError):
        parse_layers("30", 28)


def test_q4x2_is_int8_like() -> None:
    w = torch.randn(32, 128)
    q, s = quantize_q4x2(w, 32)
    assert q.shape == (2, 32, 128) and s.shape == (2, 32, 4)
    assert int(q.min()) >= -8 and int(q.max()) <= 7
    assert torch.equal(s, s.half().float())
    err2 = (dequant_q4(q[0], s[0]) + dequant_q4(q[1], s[1]) - w).pow(2).mean()
    err1 = (dequant_q4(*quantize_q4_rtn(w, 32)) - w).pow(2).mean()
    assert err2 < err1 / 100  # ~16x finer steps


@pytest.mark.parametrize("alpha", ["0.5", "auto"])
def test_awq_fold_is_exact_in_float(alpha: str) -> None:
    w = weights(1)
    ref = Ref(CFG, dict(w)).forward(IDS)
    work = dict(w)
    cos, sin = rope_tables(CFG, torch.arange(IDS.shape[1]))
    chunks = [(w["embed"][IDS], cos, sin)]
    for i in range(CFG.layers):
        awq.scale_layer(CFG, i, work, chunks, alpha, 32)
        chunks = [(h + Ref(CFG, work).attn(i, h, c, s), c, s) for h, c, s in chunks]
        chunks = [(h + Ref(CFG, work).mlp(i, h), c, s) for h, c, s in chunks]
    assert not torch.equal(work["l0.attn_norm"], w["l0.attn_norm"])
    out = Ref(CFG, work).forward(IDS)
    assert torch.allclose(out, ref, atol=2e-4), (out - ref).abs().max()


def test_quantize_model_awq_residual() -> None:
    w = weights(2)
    calib = [[int(t) for t in torch.randint(0, CFG.vocab_size, (24,))] for _ in range(6)] + [
        [int(t) for t in torch.randint(0, CFG.vocab_size, (8,))] for _ in range(4)
    ]  # two lengths, as the "mix" set
    spec = QuantSpec(awq="auto", residual=(0, 2))
    qw = quantize_model(CFG, w, spec, calib, device="cpu")
    for i in range(CFG.layers):
        for m in BODY:
            assert qw[f"l{i}.{m}"].kind == ("q4x2" if i in (0, 2) else "q4")
        assert qw[f"l{i}.attn_norm"].kind == "f32"
    wq = dequantized(w, qw, device="cpu")
    ref = Ref(CFG, w).forward(IDS)
    out = Ref(CFG, wq).forward(IDS)
    assert torch.isfinite(out).all() and (out.argmax(-1) == ref.argmax(-1)).float().mean() > 0.5
    # without AWQ the stored matrices approximate the originals directly: the residual layers
    # are ~16x finer than the int4 one
    qw = quantize_model(CFG, w, QuantSpec(awq="off", residual=(0, 2)), calib, device="cpu")
    wq = dequantized(w, qw, device="cpu")
    for m in BODY:
        rel = [float((wq[f"l{i}.{m}"] - w[f"l{i}.{m}"]).norm() / w[f"l{i}.{m}"].norm()) for i in range(3)]
        assert max(rel[0], rel[2]) < rel[1] / 8, (m, rel)


def test_container_v2_and_parity_loader(tmp_path) -> None:
    rng = np.random.default_rng(0)
    wr = container.Writer()
    q1 = rng.integers(-8, 8, size=(4, 64)).astype(np.int8)
    q2 = rng.integers(-8, 8, size=(4, 64)).astype(np.int8)
    s1 = np.full((4, 2), 0.25, np.float32)
    s2 = np.full((4, 2), 0.015625, np.float32)
    wr.add_lmq4("l0.down", q1, s1)
    wr.add_lmq4("l0.down.lo", q2, s2)
    wr.write(tmp_path / "x.lmq4", {"format": "lmkm", "version": 2, "config": {}})
    assert (tmp_path / "x.lmq4").read_bytes()[4] == 2
    meta, t = container.read(tmp_path / "x.lmq4")
    hi = container.decode(*t["l0.down"])
    lo = container.decode(*t["l0.down.lo"])
    np.testing.assert_array_equal(hi, np.repeat(s1, 32, 1) * q1)
    np.testing.assert_array_equal(lo, np.repeat(s2, 32, 1) * q2)
    wr1 = container.Writer()
    wr1.add_lmq4("l0.down", q1, s1)
    wr1.write(tmp_path / "y.lmq4", {"format": "lmkm", "version": 1, "config": {}})
    assert (tmp_path / "y.lmq4").read_bytes()[4] == 1


def test_parity_loader_sums_residuals(tmp_path) -> None:
    cfg = {k: v for k, v in CFG.to_json().items()}
    rng = np.random.default_rng(1)
    wr = container.Writer()
    want = {}
    for name, (n, k) in {"l0.o": (64, 128), "l0.qkv": (256, 64)}.items():
        q1 = rng.integers(-8, 8, size=(n, k)).astype(np.int8)
        q2 = rng.integers(-8, 8, size=(n, k)).astype(np.int8)
        s = np.full((n, k // 32), 0.5, np.float32)
        wr.add_lmq4(name, q1, s)
        wr.add_lmq4(name + ".lo", q2, s / 16)
        want[name] = q1 * 0.5 + q2 * (0.5 / 16)
    (tmp_path / "m").mkdir()
    wr.write(tmp_path / "m" / "model.lmq4", {"format": "lmkm", "version": 2, "config": cfg})
    _, w = load_container(tmp_path / "m")
    np.testing.assert_allclose(w["l0.o"], want["l0.o"])
    np.testing.assert_allclose(np.concatenate([w["l0.q"], w["l0.k"], w["l0.v"]]), want["l0.qkv"])
    assert not any(k.endswith(".lo") for k in w)


def test_calibration_short_shapes(tmp_path: Path) -> None:
    (tmp_path / "en.train.txt").write_text(
        "\n".join(f"This is calibration sentence number {i} with enough words." for i in range(40)),
        encoding="utf-8",
    )
    docs = calibration_short(lambda s: [ord(c) % 200 for c in s], docs_per_lang=2, doc_tokens=40, tatoeba=tmp_path)
    assert len(docs) == 2 and all(len(d) == 40 for d in docs)
