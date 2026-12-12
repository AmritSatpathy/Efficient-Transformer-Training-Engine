"""Reference root-mean-square normalization over the feature dimension."""

import torch
from torch import Tensor, nn

NORM_EPS = 1e-5


class RMSNorm(nn.Module):
    """Scale features by their inverse RMS and a learned gain."""

    def __init__(self, d_model: int, eps: float = NORM_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, hidden: Tensor) -> Tensor:
        values = hidden.float() if hidden.dtype in (torch.float16, torch.bfloat16) else hidden
        inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * inverse_rms * self.weight).to(hidden.dtype)
