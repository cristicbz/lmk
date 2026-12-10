"""LMKM model container (read by crates/lmk-model/src/container.rs).

Little-endian:

| offset | size | field |
|---|---|---|
| 0 | 4 | magic ``LMKM`` |
| 4 | 4 | version (1; 2 if residual ``*.lo`` matrices are present) |
| 8 | 8 | header JSON length ``h`` |
| 16 | h | header JSON (UTF-8) |
| … | | zero padding to a multiple of 64 |
| data | | tensor blobs, each starting at a 64-byte aligned offset (relative to the file start) |

Header JSON: ``{"format": "lmkm", "version": 1, "arch": "qwen3", "config": {...},
"quant": {...}, "tensors": [{"name", "dtype", "shape", "offset", "nbytes"}], ...}``.

Tensor dtypes:
* ``lmq4``: one canonical LMQ4 matrix (``core/crates/lmk-kernels/src/q4.rs``: 32-byte header,
  f16 scales ``[n][k/group]``, then the nibbles), shape ``[n, k]``.
* ``q8row``: int8 per output row: f32 scales ``[n]``, then int8 values ``[n][k]``.
* ``f32``: raw little-endian float32.

Names: ``embed`` (tied with the output head), ``norm``, ``l{i}.attn_norm``, ``l{i}.qkv``
(rows: q heads, k heads, v heads), ``l{i}.q_norm``, ``l{i}.k_norm``, ``l{i}.o``,
``l{i}.mlp_norm``, ``l{i}.gate_up`` (rows: gate, then up), ``l{i}.down``; optional residual
parts ``l{i}.{qkv,o,gate_up,down}.lo`` (LMQ4, same shape and group: the matrix is the sum). Other components
(the audio encoder, later) add their own prefixed names (``audio.*``).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ALIGN = 64


def lmq4_bytes(q: np.ndarray, s: np.ndarray) -> bytes:
    """Canonical LMQ4 (f16 scales) from int8 q [n, k] in [-8, 7] and scales [n, k/group]."""
    n, k = q.shape
    groups = s.shape[1]
    group = k // groups
    if group * groups != k or group % 16:
        raise ValueError(f"bad group: k={k}, groups={groups}")
    if q.min() < -8 or q.max() > 7:
        raise ValueError("q out of int4 range")
    s16 = s.astype(np.float16)
    if not np.array_equal(s16.astype(np.float32), s.astype(np.float32)):
        raise ValueError("scales are not f16-representable")
    head = b"LMQ4" + struct.pack("<IIIII", 1, n, k, group, 0) + b"\0" * 8
    u = (q.astype(np.int16) + 8).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return head + s16.astype("<f2").tobytes() + packed.tobytes()


def q8row_bytes(q: np.ndarray, s: np.ndarray) -> bytes:
    return s.astype("<f4").tobytes() + q.astype(np.int8).tobytes()


@dataclass
class Writer:
    tensors: list[tuple[dict, bytes]] = field(default_factory=list)

    def add(self, name: str, dtype: str, shape: list[int], data: bytes) -> None:
        self.tensors.append(({"name": name, "dtype": dtype, "shape": [int(x) for x in shape]}, data))

    def add_f32(self, name: str, a: np.ndarray) -> None:
        self.add(name, "f32", list(a.shape), np.ascontiguousarray(a, dtype="<f4").tobytes())

    def add_lmq4(self, name: str, q: np.ndarray, s: np.ndarray) -> None:
        self.add(name, "lmq4", list(q.shape), lmq4_bytes(q, s))

    def add_q8row(self, name: str, q: np.ndarray, s: np.ndarray) -> None:
        self.add(name, "q8row", list(q.shape), q8row_bytes(q, s))

    def write(self, path: Path, meta: dict, version: int | None = None) -> None:
        """``version`` defaults to 3 if any body tensor is ``q8row``, 2 if any ``*.lo`` exists, else 1."""
        if version is None:
            if any(m["dtype"] == "q8row" and m["name"] != "embed" for m, _ in self.tensors):
                version = 3
            elif any(m["name"].endswith(".lo") for m, _ in self.tensors):
                version = 2
            else:
                version = 1
        # offsets depend on the header length, which depends on the offsets: fixed point
        entries = [dict(m) for m, _ in self.tensors]
        hlen = 0
        for _ in range(8):
            off = _align(16 + hlen)
            for e, (_, data) in zip(entries, self.tensors, strict=True):
                e["offset"] = off
                e["nbytes"] = len(data)
                off = _align(off + len(data))
            header = json.dumps({**meta, "tensors": entries}, separators=(",", ":")).encode()
            if len(header) == hlen:
                break
            hlen = len(header)
        else:
            raise RuntimeError("header length did not converge")
        with path.open("wb") as f:
            f.write(b"LMKM" + struct.pack("<IQ", version, len(header)) + header)
            for e, (_, data) in zip(entries, self.tensors, strict=True):
                f.write(b"\0" * (e["offset"] - f.tell()))
                f.write(data)


def _align(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


def read(path: Path) -> tuple[dict, dict[str, tuple[dict, memoryview]]]:
    data = memoryview(path.read_bytes())
    if bytes(data[:4]) != b"LMKM":
        raise ValueError("not an LMKM file")
    version, hlen = struct.unpack("<IQ", data[4:16])
    if version not in (1, 2, 3):
        raise ValueError(f"version {version}")
    meta = json.loads(bytes(data[16 : 16 + hlen]))
    return meta, {e["name"]: (e, data[e["offset"] : e["offset"] + e["nbytes"]]) for e in meta["tensors"]}


def decode(entry: dict, blob: memoryview) -> np.ndarray:
    """Dequantised float32 array of a tensor."""
    dt = entry["dtype"]
    n, *rest = entry["shape"]
    if dt == "f32":
        return np.frombuffer(blob, dtype="<f4").reshape(entry["shape"]).copy()
    if dt == "q8row":
        k = rest[0]
        s = np.frombuffer(blob[: 4 * n], dtype="<f4")
        q = np.frombuffer(blob[4 * n :], dtype=np.int8).reshape(n, k)
        return q.astype(np.float32) * s[:, None]
    if dt == "lmq4":
        magic, ver, n2, k, group, sdt = struct.unpack("<4sIIIII", blob[:24])
        assert magic == b"LMQ4" and ver == 1 and n2 == n and sdt == 0
        g = k // group
        s = np.frombuffer(blob[32 : 32 + 2 * n * g], dtype="<f2").astype(np.float32).reshape(n, g)
        p = np.frombuffer(blob[32 + 2 * n * g :], dtype=np.uint8).reshape(n, k // 2)
        q = np.empty((n, k), dtype=np.int8)
        q[:, 0::2] = (p & 0x0F).astype(np.int8) - 8
        q[:, 1::2] = (p >> 4).astype(np.int8) - 8
        return (q.astype(np.float32).reshape(n, g, group) * s[:, :, None]).reshape(n, k)
    raise ValueError(dt)
