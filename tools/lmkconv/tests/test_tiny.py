"""Tests for top-level Qwen3 configs, LMKM v3 q8row body tensors, and ``lmkconv tiny``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from lmkconv import cli, container, hf
from lmkconv.parity import load_container


def _make_contract(dst: Path, *, vocab: int = 128, hidden: int = 64, layers: int = 2, dtype=torch.bfloat16) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    heads, kv_heads, head_dim, inter = 4, 2, 32, 96
    eos_row = vocab - 2
    other_row = vocab - 1
    cfg = {
        "model_type": "qwen3",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "eos_token_id": eos_row,
    }
    (dst / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(123)

    def r(*shape: int, scale: float = 0.05) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": r(vocab, hidden, scale=0.1),
        "model.norm.weight": (1.0 + r(hidden, scale=0.1)).to(dtype),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = (1.0 + r(hidden, scale=0.1)).to(dtype)
        tensors[p + "post_attention_layernorm.weight"] = (1.0 + r(hidden, scale=0.1)).to(dtype)
        tensors[p + "self_attn.q_proj.weight"] = r(heads * head_dim, hidden)
        tensors[p + "self_attn.k_proj.weight"] = r(kv_heads * head_dim, hidden)
        tensors[p + "self_attn.v_proj.weight"] = r(kv_heads * head_dim, hidden)
        tensors[p + "self_attn.o_proj.weight"] = r(hidden, heads * head_dim)
        tensors[p + "self_attn.q_norm.weight"] = (1.0 + r(head_dim, scale=0.1)).to(dtype)
        tensors[p + "self_attn.k_norm.weight"] = (1.0 + r(head_dim, scale=0.1)).to(dtype)
        tensors[p + "mlp.gate_proj.weight"] = r(inter, hidden)
        tensors[p + "mlp.up_proj.weight"] = r(inter, hidden)
        tensors[p + "mlp.down_proj.weight"] = r(hidden, inter)
    save_file(tensors, str(dst / "model.safetensors"))

    qwen_ids = [i * 11 + 3 for i in range(vocab - 2)] + [151643, -1]
    vmap = {"qwen_ids": qwen_ids, "other": other_row, "lang": "en", "coverage": {"tokens": 0.99}}
    (dst / "vocab_map.json").write_text(json.dumps(vmap))
    (dst / "train.json").write_text(json.dumps({"steps": 100, "lang": "en"}))


def test_read_toplevel_qwen3_config(tmp_path: Path) -> None:
    src = tmp_path / "tiny-en-test"
    _make_contract(src)
    cfg = hf.read_config(src)
    assert cfg.vocab_size == 128
    assert cfg.hidden == 64
    assert cfg.layers == 2
    assert cfg.heads == 4 and cfg.kv_heads == 2 and cfg.head_dim == 32
    assert cfg.intermediate == 96
    assert cfg.eos_token_id == 126
    _, w = hf.load_decoder(src)
    assert w["embed"].shape == (128, 64)
    assert w["l0.q"].shape == (128, 64)


def test_convert_tiny_q8_q4_q4res(tmp_path: Path) -> None:
    src = tmp_path / "tiny-en-test"
    _make_contract(src)
    tok = tmp_path / "tokenizer.bin"
    tok.write_bytes(b"LMKT" + b"\x00" * 16)

    for quant, want_ver in (("q8", 3), ("q4", 1), ("q4res", 2)):
        out = tmp_path / f"pkg-{quant}"
        args = argparse.Namespace(
            contract_dir=src,
            out=out,
            model_id=f"tiny-en-{quant}",
            quant=quant,
            group=32,
            residual="all",
            no_search=False,
            tokenizer=tok,
        )
        cli.convert_tiny(args)
        assert (out / "model.lmq4").read_bytes()[4] == want_ver
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["model_id"] == f"tiny-en-{quant}"
        assert manifest["format"] == f"lmkm/{want_ver}"
        assert manifest["lang"] == "en"
        assert set(manifest["files"]) == {"model", "tokenizer", "vocab_map"}
        assert manifest["train"] == {"steps": 100, "lang": "en"}
        meta, tensors = container.read(out / "model.lmq4")
        assert meta["model_id"] == f"tiny-en-{quant}"
        if quant == "q8":
            assert tensors["l0.qkv"][0]["dtype"] == "q8row"
            assert tensors["l0.down"][0]["dtype"] == "q8row"
        elif quant == "q4":
            assert tensors["l0.qkv"][0]["dtype"] == "lmq4"
            assert "l0.qkv.lo" not in tensors
        else:
            assert tensors["l0.qkv"][0]["dtype"] == "lmq4"
            assert "l0.qkv.lo" in tensors
        cfg, w = load_container(out)
        assert cfg.hidden == 64 and w["l0.q"].shape == (128, 64)
        assert np.isfinite(w["l0.down"]).all()
