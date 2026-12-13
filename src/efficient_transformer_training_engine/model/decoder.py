"""GPT-style decoder with pre-normalized blocks and configurable attention."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .attention import AttentionBackend, CausalSelfAttention, resolve_num_kv_heads
from .normalization import NORM_EPS, RMSNorm
from .rotary import RotaryFactors, rotary_factors

_WEIGHT_STD = 0.02


@dataclass(frozen=True, slots=True)
class DecoderConfig:
    vocab_size: int
    context_length: int
    d_model: int
    num_heads: int
    num_layers: int
    ffn_dim: int
    dropout: float = 0.0
    tie_embeddings: bool = True
    num_kv_heads: int | None = None
    position_encoding: Literal["learned", "rope"] = "learned"
    normalization: Literal["layernorm", "rmsnorm"] = "layernorm"
    feedforward: Literal["gelu", "swiglu"] = "gelu"
    attention_backend: AttentionBackend = "reference"

    def __post_init__(self) -> None:
        for name in ("vocab_size", "context_length", "d_model", "num_heads", "num_layers", "ffn_dim"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        resolve_num_kv_heads(self.num_heads, self.num_kv_heads)
        if self.position_encoding not in ("learned", "rope"):
            raise ValueError("position_encoding must be 'learned' or 'rope'")
        if self.position_encoding == "rope" and (self.d_model // self.num_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if self.normalization not in ("layernorm", "rmsnorm"):
            raise ValueError("normalization must be 'layernorm' or 'rmsnorm'")
        if self.feedforward not in ("gelu", "swiglu"):
            raise ValueError("feedforward must be 'gelu' or 'swiglu'")
        if self.attention_backend not in ("reference", "sdpa"):
            raise ValueError("attention_backend must be 'reference' or 'sdpa'")
        if type(self.dropout) not in (int, float) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(self.tie_embeddings, bool):
            raise ValueError("tie_embeddings must be a boolean")


def _normalization(config: DecoderConfig) -> nn.Module:
    norm = RMSNorm if config.normalization == "rmsnorm" else nn.LayerNorm
    return norm(config.d_model, eps=NORM_EPS)


class DecoderBlock(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.attention_norm = _normalization(config)
        self.attention = CausalSelfAttention(
            config.d_model, config.num_heads, config.dropout,
            num_kv_heads=config.num_kv_heads, backend=config.attention_backend,
        )
        self.ffn_norm = _normalization(config)
        self.ffn_up = nn.Linear(config.d_model, config.ffn_dim)
        if config.feedforward == "swiglu":
            self.ffn_gate = nn.Linear(config.d_model, config.ffn_dim)
            self.activation = nn.SiLU()
        else:
            self.ffn_gate = None
            self.activation = nn.GELU()
        self.ffn_down = nn.Linear(config.ffn_dim, config.d_model)
        self.residual_dropout = nn.Dropout(config.dropout)

    def _feed_forward(self, hidden: Tensor) -> Tensor:
        value = self.ffn_up(hidden)
        if self.ffn_gate is None:
            activated = self.activation(value)
        else:
            activated = self.activation(self.ffn_gate(hidden)) * value
        return self.ffn_down(activated)

    def forward(
        self, hidden: Tensor, future_mask: Tensor | None, rotary: RotaryFactors | None = None
    ) -> Tensor:
        attention = self.attention(self.attention_norm(hidden), future_mask, rotary)
        hidden = hidden + self.residual_dropout(attention)
        ffn = self._feed_forward(self.ffn_norm(hidden))
        return hidden + self.residual_dropout(ffn)


def _initialize(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=_WEIGHT_STD)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class DecoderLM(nn.Module):
    """Map integer token IDs of shape [B, T] to vocabulary logits [B, T, V]."""

    future_mask: Tensor | None

    def __init__(self, config: DecoderConfig, *, activation_checkpointing: bool = False) -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing = activation_checkpointing
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embeddings = (
            nn.Embedding(config.context_length, config.d_model)
            if config.position_encoding == "learned" else None
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.num_layers))
        self.final_norm = _normalization(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        future_mask = None
        if config.attention_backend == "reference":
            future_mask = torch.ones(config.context_length, config.context_length, dtype=torch.bool).triu_(1)
        self.register_buffer("future_mask", future_mask, persistent=False)
        self.apply(_initialize)
        residual_std = _WEIGHT_STD / math.sqrt(2 * config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn_down.weight, mean=0.0, std=residual_std)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embeddings.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, tokens]")
        batch_size, tokens = input_ids.shape
        if batch_size == 0 or not 1 <= tokens <= self.config.context_length:
            raise ValueError(
                f"input_ids must have a nonempty batch and 1 to {self.config.context_length} tokens"
            )

        positions = torch.arange(tokens, device=input_ids.device)
        hidden = self.token_embeddings(input_ids)
        rotary = None
        if self.position_embeddings is not None:
            hidden = hidden + self.position_embeddings(positions)
        else:
            rotary = rotary_factors(positions, self.config.d_model // self.config.num_heads, hidden.dtype)
        hidden = self.embedding_dropout(hidden)
        future_mask = None if self.future_mask is None else self.future_mask[:tokens, :tokens]
        recompute = self.activation_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if recompute:
                hidden = checkpoint(
                    block, hidden, future_mask, rotary, use_reentrant=False, preserve_rng_state=True
                )
            else:
                hidden = block(hidden, future_mask, rotary)
        return self.lm_head(self.final_norm(hidden))

    def parameter_count(self) -> int:
        """Count distinct trainable parameters, including a tied weight once."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
