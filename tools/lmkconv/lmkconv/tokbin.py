"""``tokenizer.bin``: the byte-level BPE tables the Rust tokenizer (crates/lmk-model) loads.

Little-endian layout:

| field | type |
|---|---|
| magic ``LMKT``, version ``1`` | 4 + u32 |
| ``n_vocab`` (ids ``0..n_vocab``, incl. added tokens; unused ids have length 0) | u32 |
| ``n_merges``, ``n_added``, ``eos_id`` | u32 × 3 |
| pre-tokenizer regex (UTF-8, checked by the loader), normalizer name (``NFC``) | u32 len + bytes, × 2 |
| per id: raw token bytes (byte-level alphabet decoded) | u16 len + bytes |
| merges in rank order: left id, right id | u32 × 2 each |
| added tokens: id, flags (bit 0 = special), content (UTF-8) | u32 + u8 + u16 len + bytes |

The merged token of merge ``(a, b)`` is the id whose bytes are ``bytes(a) + bytes(b)``; the
loader resolves it.
"""

from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's ``bytes_to_unicode``."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


def _s(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def build(tokenizer_json: Path) -> tuple[bytes, dict]:
    tj = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = tj["model"]
    if model["type"] != "BPE" or model.get("byte_fallback") or model.get("continuing_subword_prefix"):
        raise ValueError("expected a plain byte-level BPE model")
    if tj["normalizer"] != {"type": "NFC"}:
        raise ValueError(f"unexpected normalizer {tj['normalizer']}")
    pre = tj["pre_tokenizer"]["pretokenizers"]
    regex = pre[0]["pattern"]["Regex"]
    if pre[0]["behavior"] != "Isolated" or pre[1]["type"] != "ByteLevel" or pre[1]["use_regex"]:
        raise ValueError("unexpected pre-tokenizer")
    dec = byte_decoder()
    vocab: dict[int, bytes] = {}
    for s, i in model["vocab"].items():
        vocab[int(i)] = bytes(dec[c] for c in s)
    added = [(int(t["id"]), bool(t["special"]), t["content"]) for t in tj["added_tokens"]]
    for i, _, c in added:
        vocab[i] = c.encode()
    n_vocab = max(vocab) + 1
    by_str = {s: int(i) for s, i in model["vocab"].items()}
    merges = []
    for m in model["merges"]:
        a, b = m if isinstance(m, list) else m.split(" ")
        merges.append((by_str[a], by_str[b]))
    eos = next(i for i, _, c in added if c == "<|endoftext|>")
    out = bytearray(b"LMKT" + struct.pack("<IIIII", 1, n_vocab, len(merges), len(added), eos))
    out += _s(regex.encode()) + _s(b"NFC")
    for i in range(n_vocab):
        b = vocab.get(i, b"")
        out += struct.pack("<H", len(b)) + b
    for a, b in merges:
        out += struct.pack("<II", a, b)
    for i, special, c in added:
        cb = c.encode()
        out += struct.pack("<IBH", i, 1 if special else 0, len(cb)) + cb
    info = {"n_vocab": n_vocab, "n_merges": len(merges), "n_added": len(added), "eos": eos, "regex": regex}
    return bytes(out), info
