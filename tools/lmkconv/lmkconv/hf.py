"""Loading the Qwen3-ASR-0.6B text decoder from a Hugging Face snapshot.

Two layouts carry bit-identical decoder weights:
* ``Qwen/Qwen3-ASR-0.6B-hf`` (transformers-native): ``model.language_model.*``, tied head,
  ``tokenizer.json``;
* ``Qwen/Qwen3-ASR-0.6B`` (original): ``thinker.model.*`` + an explicit ``thinker.lm_head``
  that equals the embedding, ``vocab.json`` + ``merges.txt``.

Only the text decoder is read; the audio encoder (``audio_tower`` / ``thinker.audio_tower``)
and the projector stay out until dictation moves on device.
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DEFAULT_REPO = "Qwen/Qwen3-ASR-0.6B-hf"


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    rms_eps: float
    rope_theta: float
    tie_embeddings: bool
    eos_token_id: int  # <|endoftext|>

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    def to_json(self) -> dict:
        return asdict(self)


def resolve(repo_or_dir: str) -> Path:
    p = Path(repo_or_dir).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_or_dir, local_files_only=True))


def read_config(model_dir: Path) -> Qwen3Config:
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config") or cfg.get("thinker_config", {}).get("text_config")
    if tc is None:
        if cfg.get("model_type") == "qwen3" or "hidden_size" in cfg:
            tc = cfg
        else:
            raise ValueError(f"{model_dir}: no text_config")
    if tc.get("model_type") not in (None, "qwen3", "qwen3_asr_text"):
        raise ValueError(f"unexpected text model type {tc.get('model_type')}")
    rs = tc.get("rope_scaling") or tc.get("rope_parameters") or {}
    if rs.get("rope_type", rs.get("type", "default")) != "default":
        raise ValueError(f"unsupported rope scaling {rs}")
    # mrope sections: text-only positions are identical on all three axes -> plain RoPE
    theta = float(tc.get("rope_theta") or rs.get("rope_theta"))
    head_dim = int(tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"])
    eos_raw = tc.get("eos_token_id")
    if eos_raw is None:
        eos_raw = cfg.get("eos_token_id", 151643)
    if isinstance(eos_raw, list):
        eos_id = int(eos_raw[0]) if eos_raw else 151643
    else:
        eos_id = int(eos_raw)
    return Qwen3Config(
        vocab_size=int(tc["vocab_size"]),
        hidden=int(tc["hidden_size"]),
        layers=int(tc["num_hidden_layers"]),
        heads=int(tc["num_attention_heads"]),
        kv_heads=int(tc["num_key_value_heads"]),
        head_dim=head_dim,
        intermediate=int(tc["intermediate_size"]),
        rms_eps=float(tc["rms_norm_eps"]),
        rope_theta=theta,
        tie_embeddings=bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", True))),
        eos_token_id=eos_id,
    )


def _safetensors_index(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def _read_tensor(path: Path, header: dict, base: int, name: str) -> np.ndarray:
    meta = header[name]
    a, b = meta["data_offsets"]
    with path.open("rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    shape = meta["shape"]
    dt = meta["dtype"]
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape)
    if dt == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dt == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    raise ValueError(f"{name}: dtype {dt}")


def load_decoder(model_dir: Path) -> tuple[Qwen3Config, dict[str, np.ndarray]]:
    """Decoder weights as f32 numpy arrays under canonical names:
    ``embed``, ``norm``, ``l{i}.{attn_norm,q,k,v,o,q_norm,k_norm,mlp_norm,gate,up,down}``."""
    cfg = read_config(model_dir)
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"{model_dir}: no safetensors")
    index: dict[str, tuple[Path, dict, int]] = {}
    for f in files:
        h, base = _safetensors_index(f)
        for k in h:
            if k != "__metadata__":
                index[k] = (f, h, base)
    prefix = None
    for p in ("model.language_model.", "thinker.model.", "model."):
        if p + "embed_tokens.weight" in index:
            prefix = p
            break
    if prefix is None:
        raise ValueError("no decoder embed_tokens found")

    def get(name: str) -> np.ndarray:
        f, h, base = index[prefix + name]
        return _read_tensor(f, h, base, prefix + name)

    w: dict[str, np.ndarray] = {"embed": get("embed_tokens.weight"), "norm": get("norm.weight")}
    for i in range(cfg.layers):
        p = f"layers.{i}."
        w[f"l{i}.attn_norm"] = get(p + "input_layernorm.weight")
        w[f"l{i}.mlp_norm"] = get(p + "post_attention_layernorm.weight")
        for s in ("q", "k", "v", "o"):
            w[f"l{i}.{s}"] = get(p + f"self_attn.{s}_proj.weight")
        w[f"l{i}.q_norm"] = get(p + "self_attn.q_norm.weight")
        w[f"l{i}.k_norm"] = get(p + "self_attn.k_norm.weight")
        for s in ("gate", "up", "down"):
            w[f"l{i}.{s}"] = get(p + f"mlp.{s}_proj.weight")
    head_key = next((k for k in ("thinker.lm_head.weight", "lm_head.weight") if k in index), None)
    if head_key is not None:
        f, h, base = index[head_key]
        head = _read_tensor(f, h, base, head_key)
        if not np.array_equal(head, w["embed"]):
            raise ValueError("lm_head differs from embed_tokens: untied heads are not supported")
    return cfg, w
