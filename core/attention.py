# ARDEN 1.0 - Nex Bridge Solutions LLC
"""
Multi-Head Self-Attention with scaled_dot_product_attention (SDPA).
- Without padding (packed corpus): uses is_causal=True, the fast path.
- With padding (batched inference): combines the causal mask and the padding mask.
"""
from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_bias: bool = True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=use_bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=use_bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=use_bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=use_bias)

    def _split_heads(self, t, B, T):
        return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, t, B, T):
        return t.transpose(1, 2).contiguous().view(B, T, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self._split_heads(self.q_proj(x), B, T)
        k = self._split_heads(self.k_proj(x), B, T)
        v = self._split_heads(self.v_proj(x), B, T)
        p = self.dropout if self.training else 0.0

        if key_padding_mask is None or not bool(key_padding_mask.any()):
            if attn_mask is None:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
            else:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:
            allowed = torch.ones(T, T, dtype=torch.bool, device=x.device)
            if attn_mask is not None:
                allowed = torch.tril(allowed)
            allowed = allowed.unsqueeze(0).unsqueeze(0) & (~key_padding_mask).unsqueeze(1).unsqueeze(2)
            allowed = allowed | torch.eye(T, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(0)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=p)

        return self.out_proj(self._merge_heads(out, B, T))
