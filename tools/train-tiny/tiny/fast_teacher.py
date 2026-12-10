"""Fused inference-only Qwen3 teacher (fused QKV & gate_up + Triton fp32-accumulating LSE over bf16)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import QWEN_VALID, Qwen3Config
from .model import Qwen3Decoder, apply_rope, precompute_rope, rmsnorm

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _row_lse_bf16_kernel(
        X_ptr,
        Out_ptr,
        stride_xm,
        N,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = X_ptr + row * stride_xm
        m_i = -float("inf")
        l_i = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(x - m_new)
            # Zero out masked entries (exp(-inf - m_new) is 0, safe when m_new > -inf)
            p = tl.where(mask, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
        tl.store(Out_ptr + row, m_i + tl.log(l_i))

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def row_lse_fp32(x: torch.Tensor) -> torch.Tensor:
    """Exact fp32-accumulating logsumexp along dim=-1 for 2D bf16/f16/f32 CUDA tensors, returning [M, 1] f32."""
    if HAS_TRITON and x.is_cuda and x.ndim == 2 and x.is_contiguous():
        m, n = x.shape
        out = torch.empty((m,), dtype=torch.float32, device=x.device)
        _row_lse_bf16_kernel[(m,)](x, out, x.stride(0), n, BLOCK_N=4096, num_warps=8)
        return out.unsqueeze(-1)
    return torch.logsumexp(x.float(), dim=-1, keepdim=True)


class FusedTeacherBlock(nn.Module):
    """Drop-in inference-only Qwen3 layer with fused qkv_proj and gate_up_proj."""

    def __init__(self, layer, cfg: Qwen3Config) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.q_dim
        self.kv_dim = cfg.kv_dim
        self.rep = self.heads // self.kv_heads
        self.rms_eps = cfg.rms_norm_eps

        self.register_buffer("attn_norm", layer.input_layernorm.weight.detach().contiguous())
        self.register_buffer("mlp_norm", layer.post_attention_layernorm.weight.detach().contiguous())
        self.register_buffer("q_norm", layer.self_attn.q_norm.weight.detach().contiguous())
        self.register_buffer("k_norm", layer.self_attn.k_norm.weight.detach().contiguous())

        qkv = torch.cat(
            [
                layer.self_attn.q_proj.weight.detach(),
                layer.self_attn.k_proj.weight.detach(),
                layer.self_attn.v_proj.weight.detach(),
            ],
            dim=0,
        ).contiguous()
        self.register_buffer("qkv_w", qkv)
        self.register_buffer("o_w", layer.self_attn.o_proj.weight.detach().contiguous())

        gu = torch.cat(
            [layer.mlp.gate_proj.weight.detach(), layer.mlp.up_proj.weight.detach()],
            dim=0,
        ).contiguous()
        self.register_buffer("gate_up_w", gu)
        self.register_buffer("down_w", layer.mlp.down_proj.weight.detach().contiguous())

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = rmsnorm(x, self.attn_norm, self.rms_eps)
        qkv = F.linear(h, self.qkv_w)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = rmsnorm(q.view(b, t, self.heads, self.head_dim), self.q_norm, self.rms_eps).transpose(1, 2)
        k = rmsnorm(k.view(b, t, self.kv_heads, self.head_dim), self.k_norm, self.rms_eps).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.rep > 1))
        o = o.transpose(1, 2).reshape(b, t, self.q_dim)
        x = x + F.linear(o, self.o_w)

        hm = rmsnorm(x, self.mlp_norm, self.rms_eps)
        gate, up = F.linear(hm, self.gate_up_w).chunk(2, dim=-1)
        x = x + F.linear(F.silu(gate) * up, self.down_w)
        return x


class FusedQwen3Teacher(nn.Module):
    """Fused QKV & gate_up wrapper around a loaded Qwen3Decoder teacher."""

    def __init__(self, teacher: Qwen3Decoder, max_rope: int = 1024) -> None:
        super().__init__()
        self.cfg = teacher.cfg
        self.register_buffer("embed_w", teacher.model.embed_tokens.weight.detach().contiguous())
        self.register_buffer("norm_w", teacher.model.norm.weight.detach().contiguous())
        self.layers = nn.ModuleList([FusedTeacherBlock(layer, self.cfg) for layer in teacher.model.layers])
        c, s = precompute_rope(self.cfg.head_dim, max_rope, self.cfg.rope_theta, self.embed_w.device)
        self.register_buffer("rope_cos", c.to(self.embed_w.dtype)[None, None, :, :].contiguous())
        self.register_buffer("rope_sin", s.to(self.embed_w.dtype)[None, None, :, :].contiguous())

    @torch.no_grad()
    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, t = input_ids.shape
        x = F.embedding(input_ids, self.embed_w)
        cos = self.rope_cos[:, :, :t, :]
        sin = self.rope_sin[:, :, :t, :]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return rmsnorm(x, self.norm_w, self.cfg.rms_norm_eps)

    def make_permuted_head(self, qwen_ids: list[int]) -> FusedPermutedHead:
        return FusedPermutedHead(self.embed_w, qwen_ids)


def _teacher_logp_p_eager(lk: torch.Tensor, lse_other: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.cat([lk.float(), lse_other], dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    return log_p, log_p.exp()


_teacher_logp_p_compiled = None


def _get_teacher_logp_p(use_cuda: bool):
    global _teacher_logp_p_compiled
    if not use_cuda:
        return _teacher_logp_p_eager
    if _teacher_logp_p_compiled is None:
        _teacher_logp_p_compiled = torch.compile(_teacher_logp_p_eager, mode="default")
    return _teacher_logp_p_compiled


class FusedPermutedHead:
    """Permuted teacher lm_head using Triton fp32-accumulating LSE directly over bf16 other logits."""

    def __init__(self, embed_w: torch.Tensor, qwen_ids: list[int]) -> None:
        kept_ids = [qid for qid in qwen_ids if qid >= 0]
        kept_set = set(kept_ids)
        other_ids = [i for i in range(QWEN_VALID) if i not in kept_set]
        device = embed_w.device
        kept_idx = torch.tensor(kept_ids, dtype=torch.long, device=device)
        other_idx = torch.tensor(other_ids, dtype=torch.long, device=device)
        self.w_kept = embed_w.index_select(0, kept_idx).contiguous()
        self.w_other = embed_w.index_select(0, other_idx).contiguous()
        self.vocab_size = len(kept_ids) + 1

    @torch.no_grad()
    def log_probs_and_probs(self, h_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hc = h_chunk.to(self.w_kept.dtype)
        lk = F.linear(hc, self.w_kept)
        lo = F.linear(hc, self.w_other)
        lse_other = row_lse_fp32(lo)
        return _get_teacher_logp_p(hc.is_cuda)(lk, lse_other)
