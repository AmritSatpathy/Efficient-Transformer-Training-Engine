"""Token-level objective for already-shifted next-token targets."""

from typing import Literal

from torch import Tensor
from torch.nn import functional as F

from .._constants import IGNORE_INDEX


def next_token_loss(
    logits: Tensor, targets: Tensor, *, reduction: Literal["mean", "sum"] = "mean"
) -> Tensor:
    """Compute cross-entropy over valid targets. An all-ignored batch has zero loss."""
    if logits.ndim != 3 or logits.shape[:-1] != targets.shape:
        raise ValueError("expected logits [batch, tokens, vocab] and targets [batch, tokens]")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")

    loss_sum = F.cross_entropy(
        logits.flatten(0, 1), targets.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum"
    )
    if reduction == "sum":
        return loss_sum
    return loss_sum / targets.ne(IGNORE_INDEX).sum().clamp_min(1)
