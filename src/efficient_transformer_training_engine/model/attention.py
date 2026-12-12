"""Explicit scaled dot-product self-attention with configurable KV sharing."""

import math

import torch
from torch import Tensor, nn

from .rotary import RotaryFactors, apply_rotary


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
        self, d_model: int, num_heads: int, dropout: float, *, num_kv_heads: int | None = None
    ) -> None:
        super().__init__()
        if type(num_heads) is not int or num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if type(d_model) is not int or d_model < 1 or d_model % num_heads:
            raise ValueError("d_model must be a positive integer divisible by num_heads")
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
        self, hidden: Tensor, future_mask: Tensor, rotary: RotaryFactors | None = None
    ) -> Tensor:
        batch_size, tokens, width = hidden.shape
        query, key, value = self.qkv(hidden).split((width, self.kv_width, self.kv_width), dim=-1)
        query = query.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        key = key.unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        value = value.unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        if rotary is not None:
            query = apply_rotary(query, rotary)
            key = apply_rotary(key, rotary)

        # Each KV head multiplies all query rows in its group without expanding K/V.
        grouped_rows = self.heads_per_group * tokens
        query = query.reshape(batch_size, self.num_kv_heads, grouped_rows, self.head_dim)
        scores = (query @ key.transpose(-2, -1)).reshape(batch_size, self.num_heads, tokens, tokens)
        scores = scores * self.scale
        scores = scores.masked_fill(future_mask, -torch.inf)
        probabilities = self.attention_dropout(scores.softmax(dim=-1))
        probabilities = probabilities.reshape(batch_size, self.num_kv_heads, grouped_rows, tokens)
        attended = probabilities @ value
        attended = attended.reshape(batch_size, self.num_heads, tokens, self.head_dim)
        return self.out_proj(attended.transpose(1, 2).reshape(batch_size, tokens, width))
