"""PyTorch optimizer selection and educational single-tensor update rules."""

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer

from .config import TrainingConfig

type _Parameters = Iterable[Tensor] | Iterable[dict[str, Any]]
type _Closure = Callable[[], Tensor]


def build_optimizer(params: Iterable[Tensor], config: TrainingConfig) -> Optimizer:
    """Use PyTorch implementations for trainer runs."""
    optimizers = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    return optimizers[config.optimizer](
        params, lr=config.learning_rate, weight_decay=config.weight_decay
    )


class _ReferenceOptimizer(Optimizer):
    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if isinstance(param_group, dict):
            options = self.defaults | param_group
            for key in ("lr", "weight_decay", "eps"):
                if key in options:
                    value = options[key]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"{key} must be finite and nonnegative")
            if "betas" in options:
                betas = options["betas"]
                if not isinstance(betas, (tuple, list)) or len(betas) != 2 or any(
                    type(beta) not in (int, float) or not 0 <= beta < 1 for beta in betas
                ):
                    raise ValueError("betas must contain two coefficients in [0, 1)")
        super().add_param_group(param_group)

    def _prepare_step(self, closure: _Closure | None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is not None and (
                    parameter.layout != torch.strided
                    or grad.layout != torch.strided
                    or not parameter.is_floating_point()
                ):
                    raise RuntimeError("reference optimizers require dense real floating-point tensors")
        return loss


class ReferenceSGD(_ReferenceOptimizer):
    """Plain SGD with optional coupled L2 decay."""

    def __init__(
        self, params: _Parameters, lr: float = 1e-3, *, weight_decay: float = 0.0
    ) -> None:
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure: _Closure | None = None) -> Tensor | None:
        loss = self._prepare_step(closure)
        for group in self.param_groups:
            lr, decay = group["lr"], group["weight_decay"]
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if decay:
                    grad = grad.add(parameter, alpha=decay)
                parameter.add_(grad, alpha=-lr)
        return loss


class ReferenceAdam(_ReferenceOptimizer):
    """Adam with bias-corrected moments and optional coupled L2 decay."""

    _decoupled_decay = False

    def __init__(
        self,
        params: _Parameters,
        lr: float = 1e-3,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure: _Closure | None = None) -> Tensor | None:
        loss = self._prepare_step(closure)
        for group in self.param_groups:
            lr, decay, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if decay:
                    if self._decoupled_decay:
                        parameter.mul_(1 - lr * decay)
                    else:
                        grad = grad.add(parameter, alpha=decay)

                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"] += 1
                step, mean, mean_sq = state["step"], state["exp_avg"], state["exp_avg_sq"]
                mean.lerp_(grad, 1 - beta1)
                mean_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                step_size = lr / (1 - beta1**step)
                denominator = mean_sq.sqrt().div_(math.sqrt(1 - beta2**step)).add_(eps)
                parameter.addcdiv_(mean, denominator, value=-step_size)
        return loss


class ReferenceAdamW(ReferenceAdam):
    """AdamW with multiplicative decay separate from the gradient moments."""

    _decoupled_decay = True

    def __init__(
        self,
        params: _Parameters,
        lr: float = 1e-3,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, lr, betas=betas, eps=eps, weight_decay=weight_decay)
