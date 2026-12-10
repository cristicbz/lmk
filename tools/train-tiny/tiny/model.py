"""Qwen3 text decoder in PyTorch matching HF Qwen3 and tools/lmkconv/lmkconv/ref.py bit-for-bit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .config import Qwen3Config, resolve_teacher_dir


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, self.weight, self.eps)


def precompute_rope(
    head_dim: int, max_pos: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float64, device=device)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().float(), emb.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half RoPE to x of shape [B, H, T, D]; cos/sin are [1, 1, T, D]."""
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    c = cos if cos.dtype == x.dtype else cos.to(x.dtype)
    s = sin if sin.dtype == x.dtype else sin.to(x.dtype)
    return x * c + rot * s


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.q_dim
        self.kv_dim = cfg.kv_dim
        self.rep = self.heads // self.kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.rep > 1))
        out = out.transpose(1, 2).reshape(b, t, self.q_dim)
        return self.o_proj(out)


class Qwen3MLP(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Block(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = Qwen3MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3ModelBody(nn.Module):
    """Named ``model`` inside Qwen3Decoder so HF safetensors keys match ``model.*`` verbatim."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen3Block(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3Decoder(nn.Module):
    """Standard tied-embedding Qwen3 causal LM matching HF Qwen3ForCausalLM state_dict keys."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3ModelBody(cfg)
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.cfg.num_hidden_layers)
        nn.init.normal_(self.model.embed_tokens.weight, mean=0.0, std=std)
        nn.init.ones_(self.model.norm.weight)
        for layer in self.model.layers:
            nn.init.ones_(layer.input_layernorm.weight)
            nn.init.ones_(layer.post_attention_layernorm.weight)
            nn.init.ones_(layer.self_attn.q_norm.weight)
            nn.init.ones_(layer.self_attn.k_norm.weight)
            nn.init.normal_(layer.self_attn.q_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.k_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.v_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.mlp.gate_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.up_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=resid_std)

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cos is None
            or self._rope_cos.device != device
            or self._rope_cos.dtype != dtype
            or self._rope_cos.shape[2] < seq_len
        ):
            alloc = max(seq_len, 512)
            c, s = precompute_rope(self.cfg.head_dim, alloc, self.cfg.rope_theta, device)
            self._rope_cos = c.to(dtype)[None, None, :, :].contiguous()
            self._rope_sin = s.to(dtype)[None, None, :, :].contiguous()
        return self._rope_cos[:, :, :seq_len, :], self._rope_sin[:, :, :seq_len, :]

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return final-normed hidden states [B, T, hidden_size]."""
        _, t = input_ids.shape
        x = self.model.embed_tokens(input_ids)
        cos, sin = self._get_rope(t, input_ids.device, x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        return self.model.norm(x)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.model.embed_tokens.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.hidden(input_ids))

    def save_hf_safetensors(self, path: Path, dtype: torch.dtype = torch.bfloat16) -> None:
        """Save tied HF Qwen3 safetensors (model.* keys only)."""
        tensors = {k: v.detach().to(device="cpu", dtype=dtype).contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, str(path))


def load_teacher(
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    teacher_dir: Path | None = None,
) -> Qwen3Decoder:
    """Load ONLY the Qwen3-ASR-0.6B text decoder from local HF cache into Qwen3Decoder."""
    model_dir = teacher_dir or resolve_teacher_dir()
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen3Config.from_hf_dict(cfg_dict)
    decoder = Qwen3Decoder(cfg)

    sf_files = sorted(model_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No safetensors in {model_dir}")

    sd: dict[str, torch.Tensor] = {}
    prefixes = ("model.language_model.", "thinker.model.", "model.")
    for sf in sf_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            prefix = next((p for p in prefixes if p + "embed_tokens.weight" in keys), None)
            if prefix is None:
                continue
            for k in keys:
                if k.startswith(prefix):
                    local_k = "model." + k[len(prefix) :]
                    sd[local_k] = f.get_tensor(k)

    missing, unexpected = decoder.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Teacher state_dict mismatch: missing={missing}, unexpected={unexpected}")

    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)
    return decoder.to(device=device, dtype=dtype)


def load_student(
    model_dir: Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[Qwen3Decoder, dict]:
    """Load an exported student handoff directory (config.json + model.safetensors + vocab_map.json)."""
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen3Config.from_hf_dict(cfg_dict)
    vmap = json.loads((model_dir / "vocab_map.json").read_text(encoding="utf-8"))
    model = Qwen3Decoder(cfg)
    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model.to(device=device, dtype=dtype), vmap
