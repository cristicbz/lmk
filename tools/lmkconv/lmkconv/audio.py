"""Qwen3-ASR-0.6B audio encoder -> ``audio.lmq4`` (dictation on device, ``lmk-model/ASR.md``).

    uv run lmkconv audio [--model Qwen/Qwen3-ASR-0.6B-hf] --out DIR [--quant q4|q4x2|f32] [--conv q4|q4x2|f32]

One LMKM container next to the keyboard's ``model.lmq4`` (a separate, optional download: only
dictation needs it). Tensors (``audio.*``; matrices ``[n_out, k_in]``):

* front end (exported, so the device computes bit for bit what the processor does):
  ``audio.window`` f32 [400] (torch's periodic Hann), ``audio.mel`` f32 [201, 128] (Slaney mel
  filters), ``audio.pos`` f32 [13, 896] (the sinusoidal positions of one 1 s chunk);
* ``audio.conv1.w`` f32 [480, 9] (1 -> 480 channels, 3x3) + ``.b``;
  ``audio.conv{2,3}.w`` [480, 4320] (480 -> 480, 3x3, im2col columns ``ci*9 + ky*3 + kx``) + ``.b``;
  ``audio.conv_out.w`` [896, 7680] (columns ``c*16 + f``, no bias);
* per layer ``audio.l{i}.``: ``ln1.{w,b}``, ``qkv.w`` [2688, 896] (rows q, k, v) + ``qkv.b``,
  ``o.w`` + ``o.b``, ``ln2.{w,b}``, ``fc1.w`` [3584, 896] + ``.b``, ``fc2.w`` [896, 3584] + ``.b``;
* ``audio.ln_post.{w,b}``, ``audio.proj1.w`` [896, 896] + ``.b``, ``audio.proj2.w`` [1024, 896] + ``.b``.

Matrices are ``lmq4`` (int4 g32 RTN with clip search), ``lmq4`` + ``<name>.lo`` (``q4x2``: residual
int4, ~int8 precision) or ``f32`` (the unquantised reference, for parity tests). Biases, norms and
conv1 are f32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import container
from .hf import DEFAULT_REPO, _read_tensor, _safetensors_index, resolve
from .quant import quantize_q4_rtn, quantize_q4x2

log = logging.getLogger("lmkconv.audio")


def load_encoder(model_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """(audio config, f32 arrays of ``audio_tower.*`` + ``multi_modal_projector.*`` without the
    prefix ``model.`` / ``thinker.``)."""
    cfg = json.loads((model_dir / "config.json").read_text())
    ac = cfg.get("audio_config") or cfg.get("thinker_config", {}).get("audio_config")
    if ac is None:
        raise ValueError(f"{model_dir}: no audio_config")
    out: dict[str, np.ndarray] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        h, base = _safetensors_index(f)
        for k in h:
            for p in ("model.", "thinker."):
                if k.startswith(p + "audio_tower.") or k.startswith(p + "multi_modal_projector."):
                    out[k[len(p) :]] = _read_tensor(f, h, base, k)
    if not out:
        raise ValueError(f"{model_dir}: no audio tower weights")
    return {**ac, "audio_token_id": cfg.get("audio_token_id", 151676)}, out


def front_end_tables(ac: dict) -> dict[str, np.ndarray]:
    """The processor's Hann window, mel filters and the encoder's chunk position table."""
    from transformers.audio_utils import mel_filter_bank

    window = torch.hann_window(400).numpy().astype(np.float32)
    mel = mel_filter_bank(
        num_frequency_bins=201,
        num_mel_filters=int(ac["num_mel_bins"]),
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    ).astype(np.float32)
    d = int(ac["d_model"])
    log_inc = np.log(10000) / (d // 2 - 1)
    inv = torch.exp(-log_inc * torch.arange(d // 2).float())
    t = torch.arange(int(ac["max_position_embeddings"]))[:, None] * inv[None, :]
    pos = torch.cat([torch.sin(t), torch.cos(t)], dim=1).numpy().astype(np.float32)
    return {"window": window, "mel": mel, "pos": pos}


def matrices(w: dict[str, np.ndarray], layers: int) -> dict[str, np.ndarray]:
    """Canonical names -> [n_out, k_in] f32 matrices."""
    m: dict[str, np.ndarray] = {}
    for c in (2, 3):
        cw = w[f"audio_tower.conv2d{c}.weight"]
        m[f"conv{c}.w"] = cw.reshape(cw.shape[0], -1)
    m["conv_out.w"] = w["audio_tower.conv_out.weight"]
    for i in range(layers):
        p = f"audio_tower.layers.{i}."
        m[f"l{i}.qkv.w"] = np.concatenate([w[p + f"self_attn.{s}_proj.weight"] for s in ("q", "k", "v")])
        m[f"l{i}.o.w"] = w[p + "self_attn.out_proj.weight"]
        m[f"l{i}.fc1.w"] = w[p + "fc1.weight"]
        m[f"l{i}.fc2.w"] = w[p + "fc2.weight"]
    m["proj1.w"] = w["multi_modal_projector.linear_1.weight"]
    m["proj2.w"] = w["multi_modal_projector.linear_2.weight"]
    return m


def vectors(w: dict[str, np.ndarray], layers: int) -> dict[str, np.ndarray]:
    v: dict[str, np.ndarray] = {
        "conv1.w": w["audio_tower.conv2d1.weight"].reshape(-1, 9),
        "conv1.b": w["audio_tower.conv2d1.bias"],
        "conv2.b": w["audio_tower.conv2d2.bias"],
        "conv3.b": w["audio_tower.conv2d3.bias"],
    }
    for i in range(layers):
        p = f"audio_tower.layers.{i}."
        v[f"l{i}.ln1.w"] = w[p + "self_attn_layer_norm.weight"]
        v[f"l{i}.ln1.b"] = w[p + "self_attn_layer_norm.bias"]
        v[f"l{i}.qkv.b"] = np.concatenate([w[p + f"self_attn.{s}_proj.bias"] for s in ("q", "k", "v")])
        v[f"l{i}.o.b"] = w[p + "self_attn.out_proj.bias"]
        v[f"l{i}.ln2.w"] = w[p + "final_layer_norm.weight"]
        v[f"l{i}.ln2.b"] = w[p + "final_layer_norm.bias"]
        v[f"l{i}.fc1.b"] = w[p + "fc1.bias"]
        v[f"l{i}.fc2.b"] = w[p + "fc2.bias"]
    v["ln_post.w"] = w["audio_tower.ln_post.weight"]
    v["ln_post.b"] = w["audio_tower.ln_post.bias"]
    v["proj1.b"] = w["multi_modal_projector.linear_1.bias"]
    v["proj2.b"] = w["multi_modal_projector.linear_2.bias"]
    return v


def convert_audio(args: argparse.Namespace) -> None:
    src = resolve(args.model)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    ac, w = load_encoder(src)
    layers = int(ac["encoder_layers"])
    wr = container.Writer()
    for name, a in front_end_tables(ac).items():
        wr.add_f32(f"audio.{name}", a)
    for name, a in vectors(w, layers).items():
        wr.add_f32(f"audio.{name}", a.astype(np.float32))
    t0 = time.time()
    qbytes = 0
    for name, a in matrices(w, layers).items():
        kind = args.conv if name.startswith("conv") else args.quant
        full = f"audio.{name}"
        if kind == "f32":
            wr.add_f32(full, a)
            continue
        t = torch.from_numpy(np.ascontiguousarray(a))
        if kind == "q4x2":
            q, s = quantize_q4x2(t, args.group)
            wr.add_lmq4(full, q[0].numpy(), s[0].numpy())
            wr.add_lmq4(full + ".lo", q[1].numpy(), s[1].numpy())
        else:
            q, s = quantize_q4_rtn(t, args.group)
            wr.add_lmq4(full, q.numpy(), s.numpy())
        qbytes += a.size
    log.info("quantised %d matrix weights in %.1f s", qbytes, time.time() - t0)
    cfg = {
        "d_model": int(ac["d_model"]),
        "layers": layers,
        "heads": int(ac["encoder_attention_heads"]),
        "ffn": int(ac["encoder_ffn_dim"]),
        "mels": int(ac["num_mel_bins"]),
        "conv_channels": int(ac["downsample_hidden_size"]),
        "output_dim": int(ac["output_dim"]),
        "n_window": int(ac["n_window"]),
        "n_window_infer": int(ac["n_window_infer"]),
        "positions": int(ac["max_position_embeddings"]),
        "audio_token_id": int(ac["audio_token_id"]),
        "sample_rate": 16000,
        "n_fft": 400,
        "hop": 160,
        "min_samples": 8000,
    }
    quant = {
        "layers": args.quant,
        "conv": args.conv,
        "group": args.group,
        "method": "rtn + clip search",
        "activations": f"int8 dynamic, one scale per (row, {args.group}-column group)",
    }
    revision = src.name if "snapshots" in str(src) else None
    meta = {
        "format": "lmkm",
        "version": 1,
        "arch": "qwen3_asr_audio",
        "config": cfg,
        "quant": quant,
        "source": {"repo": args.model, "revision": revision},
    }
    path = out / args.name
    wr.write(path, meta)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {"path": args.name, "bytes": path.stat().st_size, "sha256": h, "config": cfg, "quant": quant}
    man_path = out / "manifest.json"
    if man_path.exists():
        # a model package: the client finds the encoder (an optional download) under files.audio
        man = json.loads(man_path.read_text())
        man["files"]["audio"] = {"path": args.name, "bytes": info["bytes"], "sha256": h}
        man["audio"] = {"config": cfg, "quant": quant, "source": meta["source"]}
        man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        log.info("manifest: files.audio = %s", args.name)
    else:
        (out / (args.name + ".json")).write_text(json.dumps(info, indent=1) + "\n")
    log.info("wrote %s: %.1f MB", path, path.stat().st_size / 1e6)


def add_parser(sub: argparse._SubParsersAction) -> None:
    a = sub.add_parser("audio", help="the audio encoder (dictation) -> audio.lmq4")
    a.add_argument("--model", default=DEFAULT_REPO)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--name", default="audio.lmq4")
    a.add_argument("--quant", choices=["q4", "q4x2", "f32"], default="q4", help="transformer + projector matrices")
    a.add_argument("--conv", choices=["q4", "q4x2", "f32"], default="q4", help="conv2/conv3/conv_out matrices")
    a.add_argument("--group", type=int, default=32)
