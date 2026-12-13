"""Reference and PyTorch SDPA attention with configurable KV sharing."""

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .rotary import RotaryFactors, apply_rotary

type AttentionBackend = Literal["reference", "sdpa"]
SDPA_FALLBACK_EVENT = "ette::reference_attention_fallback"


def resolve_num_kv_heads(num_heads: int, num_kv_heads: int | None) -> int:
    """Resolve the default MHA head count and enforce equal-sized query groups."""
    if num_kv_heads is None:
        return num_heads
    if type(num_kv_heads) is not int or not 1 <= num_kv_heads <= num_heads:
        raise ValueError("num_kv_heads must be a positive integer at most num_heads")
    if num_heads % num_kv_heads:
        raise ValueError("num_heads must be divisible by num_kv_heads")
    return num_kv_heads


class CausalSelfAttention(nn.Module):
    """Share each KV head among an equal number of consecutive query heads."""

    def __init__(
        self, d_model: int, num_heads: int, dropout: float, *,
        num_kv_heads: int | None = None, backend: AttentionBackend = "reference",
    ) -> None:
        super().__init__()
        if type(num_heads) is not int or num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if type(d_model) is not int or d_model < 1 or d_model % num_heads:
            raise ValueError("d_model must be a positive integer divisible by num_heads")
        if backend not in ("reference", "sdpa"):
            raise ValueError("attention backend must be 'reference' or 'sdpa'")
        self.backend = backend
        self.num_heads = num_heads
        self.num_kv_heads = resolve_num_kv_heads(num_heads, num_kv_heads)
        self.head_dim = d_model // num_heads
        self.heads_per_group = num_heads // self.num_kv_heads
        self.kv_width = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, d_model + 2 * self.kv_width)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(
        self, hidden: Tensor, future_mask: Tensor | None, rotary: RotaryFactors | None = None
    ) -> Tensor:
        batch_size, tokens, width = hidden.shape
        query, key, value = self.qkv(hidden).split((width, self.kv_width, self.kv_width), dim=-1)
        query = query.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        key = key.unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        value = value.unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        if rotary is not None:
            query = apply_rotary(query, rotary)
            key = apply_rotary(key, rotary)

        if self.backend == "sdpa":
            try:
                attended = self._sdpa(query, key, value, future_mask)
            except RuntimeError as error:
                no_kernel = "No available kernel" in str(error) or "No viable backend" in str(error)
                if isinstance(error, torch.OutOfMemoryError) or not no_kernel:
                    raise
                with torch.profiler.record_function(SDPA_FALLBACK_EVENT):
                    attended = self._reference(query, key, value, future_mask)
        else:
            attended = self._reference(query, key, value, future_mask)
        return self.out_proj(attended.transpose(1, 2).reshape(batch_size, tokens, width))

    def _sdpa(
        self, query: Tensor, key: Tensor, value: Tensor, future_mask: Tensor | None
    ) -> Tensor:
        native_gqa = self.heads_per_group > 1 and query.device.type == "cuda"
        if self.heads_per_group > 1 and not native_gqa:
            key = key.repeat_interleave(self.heads_per_group, dim=1)
            value = value.repeat_interleave(self.heads_per_group, dim=1)
        return F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=None if future_mask is None else ~future_mask,
            is_causal=future_mask is None,
            dropout_p=self.attention_dropout.p if self.training else 0.0,
            enable_gqa=native_gqa,
        )

    def _reference(
        self, query: Tensor, key: Tensor, value: Tensor, future_mask: Tensor | None
    ) -> Tensor:
        batch_size, _, tokens, _ = query.shape
        if future_mask is None:
            future_mask = torch.ones(tokens, tokens, dtype=torch.bool, device=query.device).triu_(1)
        # Each KV head multiplies all query rows in its group without expanding K/V.
        grouped_rows = self.heads_per_group * tokens
        query = query.reshape(batch_size, self.num_kv_heads, grouped_rows, self.head_dim)
        scores = (query @ key.transpose(-2, -1)).reshape(batch_size, self.num_heads, tokens, tokens)
        scores = scores * self.scale
        scores = scores.masked_fill(future_mask, -torch.inf)
        probabilities = self.attention_dropout(scores.softmax(dim=-1))
        probabilities = probabilities.reshape(batch_size, self.num_kv_heads, grouped_rows, tokens)
        attended = probabilities @ value
        return attended.reshape(batch_size, self.num_heads, tokens, self.head_dim)
