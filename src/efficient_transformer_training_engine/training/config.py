"""Training configuration and the learning-rate schedule."""

import math
from dataclasses import dataclass
from typing import Literal

type Precision = Literal["fp32", "fp16", "bf16"]


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    max_steps: int | None = None
    max_tokens: int | None = None
    schedule_steps: int | None = None
    micro_batch_size: int = 4
    accumulation_steps: int = 1
    eval_batch_size: int = 4
    learning_rate: float = 3e-4
    min_learning_rate: float = 0.0
    warmup_steps: int = 0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    validate_every: int = 10
    checkpoint_every: int = 10
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    seed: int = 42
    data_seed: int = 42
    device: str = "cpu"
    optimizer: Literal["sgd", "adam", "adamw"] = "adamw"
    precision: Precision = "fp32"
    activation_checkpointing: bool = False
    allow_precision_fallback: bool = False
    max_train_seconds: float | None = None
    max_peak_allocated_bytes: int | None = None
    validation_context_length: int | None = None
    shuffle_training: bool = True

    def __post_init__(self) -> None:
        for name in (
            "micro_batch_size", "accumulation_steps", "eval_batch_size", "validate_every",
            "checkpoint_every",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "max_steps", "max_tokens", "schedule_steps", "early_stopping_patience",
            "max_peak_allocated_bytes", "validation_context_length",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer when set")
        if self.max_train_seconds is not None and (
            type(self.max_train_seconds) not in (int, float)
            or not math.isfinite(self.max_train_seconds)
            or self.max_train_seconds <= 0
        ):
            raise ValueError("max_train_seconds must be finite and positive when set")
        if self.max_steps is None and self.max_tokens is None and self.max_train_seconds is None:
            raise ValueError("set max_steps or max_tokens or max_train_seconds")
        if self.max_steps is None and self.schedule_steps is None:
            raise ValueError("training without max_steps requires schedule_steps")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.schedule_horizon:
            raise ValueError("warmup_steps must be nonnegative and less than the schedule horizon")
        for name in (
            "learning_rate", "min_learning_rate", "weight_decay", "max_grad_norm",
            "early_stopping_min_delta",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.min_learning_rate > self.learning_rate:
            raise ValueError("learning_rate must be positive and at least min_learning_rate")
        if self.max_grad_norm == 0:
            raise ValueError("max_grad_norm must be positive")
        for name in ("seed", "data_seed"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**64:
                raise ValueError(f"{name} must be an unsigned 64-bit integer")
        if not isinstance(self.device, str):
            raise ValueError("device must be a string")
        if self.optimizer not in ("sgd", "adam", "adamw"):
            raise ValueError("optimizer must be 'sgd', 'adam', or 'adamw'")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be 'fp32', 'fp16', or 'bf16'")
        for name in ("activation_checkpointing", "allow_precision_fallback", "shuffle_training"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")

    @property
    def schedule_horizon(self) -> int:
        horizon = self.schedule_steps if self.schedule_steps is not None else self.max_steps
        assert horizon is not None
        return horizon


def learning_rate_at(config: TrainingConfig, step: int) -> float:
    """Return the LR for a one-based update attempt."""
    if type(step) is not int or step < 1:
        raise ValueError("step must be a positive integer")
    if step <= config.warmup_steps:
        return config.learning_rate * (step / config.warmup_steps)
    peak_step = max(1, config.warmup_steps)
    progress = min(1.0, (step - peak_step) / max(1, config.schedule_horizon - peak_step))
    weight = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + (config.learning_rate - config.min_learning_rate) * weight
