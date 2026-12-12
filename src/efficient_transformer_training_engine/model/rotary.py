"""Rotary position encoding for adjacent query and key coordinate pairs."""

import torch
from torch import Tensor

RotaryFactors = tuple[Tensor, Tensor]
_BASE = 10_000.0


def rotary_factors(positions: Tensor, head_dim: int, dtype: torch.dtype) -> RotaryFactors:
    """Return cosine and sine tables of shape [T, head_dim / 2]."""
    if head_dim < 2 or head_dim % 2:
        raise ValueError("RoPE requires a positive even head dimension")
    phase_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    coordinates = torch.arange(0, head_dim, 2, dtype=phase_dtype, device=positions.device)
    frequencies = _BASE ** (-coordinates / head_dim)
    phases = positions.to(phase_dtype).unsqueeze(-1) * frequencies
    return phases.cos(), phases.sin()


def apply_rotary(heads: Tensor, factors: RotaryFactors) -> Tensor:
    """Rotate adjacent pairs in [B, H, T, head_dim] without changing its dtype."""
    cos, sin = factors
    even, odd = heads[..., ::2], heads[..., 1::2]
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(heads.dtype)
