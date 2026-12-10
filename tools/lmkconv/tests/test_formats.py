"""Format round-trips and quantiser properties (no model download needed)."""

from __future__ import annotations

import struct

import numpy as np
import torch

from lmkconv import container
from lmkconv.quant import (
    dequant_q4,
    f16_round,
    quant_acts,
    quantize_q4_gptq,
    quantize_q4_rtn,
    quantize_q8_rows,
)


def test_lmq4_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    q = rng.integers(-8, 8, size=(5, 64)).astype(np.int8)
    s = f16_round(torch.tensor(rng.normal(size=(5, 2)), dtype=torch.float32)).numpy()
    w = container.Writer()
    w.add_lmq4("m", q, s)
    w.add_f32("v", np.arange(7, dtype=np.float32))
    qq, ss = quantize_q8_rows(torch.tensor(rng.normal(size=(3, 32)), dtype=torch.float32))
    w.add_q8row("e", qq.numpy(), ss.numpy())
    w.write(tmp_path / "x.lmq4", {"format": "lmkm", "version": 1, "config": {"a": 1}})
    meta, t = container.read(tmp_path / "x.lmq4")
    assert meta["config"] == {"a": 1}
    for e, _ in t.values():
        assert e["offset"] % 64 == 0
    m = container.decode(*t["m"])
    want = q.astype(np.float32).reshape(5, 2, 32) * s[:, :, None]
    np.testing.assert_array_equal(m, want.reshape(5, 64))
    np.testing.assert_array_equal(container.decode(*t["v"]), np.arange(7, dtype=np.float32))
    np.testing.assert_array_equal(container.decode(*t["e"]), (qq.float() * ss[:, None]).numpy())
    # LMQ4 header + nibble order: column 2i low nibble, 2i+1 high nibble, offset binary
    e, blob = t["m"]
    magic, ver, n, k, group, dt = struct.unpack("<4sIIIII", bytes(blob[:24]))
    assert (magic, ver, n, k, group, dt) == (b"LMQ4", 1, 5, 64, 32, 0)
    b0 = blob[32 + 2 * 5 * 2]
    assert b0 & 0xF == q[0, 0] + 8 and b0 >> 4 == q[0, 1] + 8


def test_q4_rtn_grid():
    w = torch.randn(16, 128)
    q, s = quantize_q4_rtn(w, 32, search=False)
    assert q.min() >= -8 and q.max() <= 7
    # the signed peak of every group maps to -8 (Q4_0 grid)
    g = w.reshape(16, 4, 32)
    peak = g.gather(-1, g.abs().argmax(-1, keepdim=True))[..., 0]
    assert torch.allclose(peak / s, torch.full_like(s, -8.0), atol=0.02)
    # clip search never increases the squared error
    q2, s2 = quantize_q4_rtn(w, 32, search=True)
    e1 = ((dequant_q4(q, s) - w) ** 2).reshape(16, 4, 32).sum(-1)
    e2 = ((dequant_q4(q2, s2) - w) ** 2).reshape(16, 4, 32).sum(-1)
    assert (e2 <= e1 + 1e-6).all()


def test_gptq_beats_rtn_on_correlated_inputs():
    torch.manual_seed(0)
    x = torch.randn(4096, 64) @ torch.randn(64, 64)  # correlated features
    w = torch.randn(32, 64)
    h = x.T @ x / len(x)
    qr, sr = quantize_q4_rtn(w, 32)
    qg, sg = quantize_q4_gptq(w, h, 32)
    err = lambda q, s: (((dequant_q4(q, s) - w) @ x.T) ** 2).mean().item()  # noqa: E731
    assert err(qg, sg) < err(qr, sr)


def test_act_quant_matches_device_rule():
    x = torch.tensor([[0.5, -1.0, 0.25, 0.0] * 8 + [3.0] * 32])
    y = quant_acts(x, 32)
    # group 0: amax 1 -> step 1/127; group 1: constant -> exact
    assert torch.allclose(y[0, :32], torch.round(x[0, :32] * 127) / 127)
    assert torch.equal(y[0, 32:], x[0, 32:])
