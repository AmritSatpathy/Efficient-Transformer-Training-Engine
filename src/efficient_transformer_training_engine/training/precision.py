"""Runtime precision selection and FP16 update mechanics."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.amp import GradScaler
from torch.optim import Optimizer

from .config import Precision


@dataclass(frozen=True, slots=True)
class PrecisionPolicy:
    mode: Precision
    fallback_reason: str | None = None

    def autocast(self, device: torch.device) -> torch.autocast:
        if self.mode == "fp32":
            return torch.autocast(device.type, enabled=False)
        dtype = torch.float16 if self.mode == "fp16" else torch.bfloat16
        return torch.autocast(device.type, dtype=dtype)


def resolve_precision(
    requested: Precision, device: torch.device, *, allow_fallback: bool
) -> PrecisionPolicy:
    if requested == "fp32":
        return PrecisionPolicy(requested)

    reason = None
    if device.type != "cuda" or not torch.cuda.is_available():
        reason = f"{requested} mixed precision requires an available CUDA device"
    elif not torch.amp.autocast_mode.is_autocast_available("cuda"):
        reason = "CUDA autocast is unavailable in this PyTorch environment"
    elif requested == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                reason = f"native bf16 is unavailable on {device}"

    if reason is None:
        return PrecisionPolicy(requested)
    if allow_fallback:
        return PrecisionPolicy("fp32", reason)
    raise ValueError(f"{reason}. Select fp32 or enable allow_precision_fallback.")


def _contains_nonfinite(gradients: Iterable[Tensor]) -> bool:
    return any(not gradient.isfinite().all().item() for gradient in gradients)


def scaled_optimizer_step(
    optimizer: Optimizer,
    parameters: Iterable[Tensor],
    scaler: GradScaler,
    *,
    max_grad_norm: float,
    finite_loss: bool,
) -> tuple[float | None, bool, float]:
    """Unscale once, clip only finite gradients, and let GradScaler skip overflow."""
    scale = scaler.get_scale()
    if not math.isfinite(scale) or scale <= 0:
        raise FloatingPointError("invalid gradient loss scale")
    params = list(parameters)
    gradients = [param.grad for param in params if param.grad is not None]
    # A scale below one can overflow during unscale itself. GradScaler checks the scaled values.
    overflow_before_unscale = scale < 1 and _contains_nonfinite(gradients)
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.get_total_norm(gradients)
    grad_norm = float(norm.item())
    skipped = not math.isfinite(grad_norm)
    if skipped:
        detected = _contains_nonfinite(gradients) if scale >= 1 else overflow_before_unscale
        if not detected:
            raise FloatingPointError("non-finite gradient norm without a detectable scaled overflow")
    else:
        if not finite_loss:
            raise FloatingPointError("non-finite training loss with finite gradients")
        torch.nn.utils.clip_grads_with_norm_(params, max_grad_norm, norm)

    scaler.step(optimizer)
    scaler.update()
    return (None if skipped else grad_norm), skipped, scale
