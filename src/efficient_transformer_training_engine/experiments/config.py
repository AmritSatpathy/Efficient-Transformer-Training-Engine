"""Explicit, independent budget protocols and candidate configuration."""

import math
import re
from dataclasses import dataclass, replace
from typing import Literal

from ..model import DecoderConfig
from ..profiling import ProfileConfig
from ..training import TrainingConfig

type Protocol = Literal["tokens", "parameters", "wall_time", "peak_memory"]


@dataclass(frozen=True, slots=True)
class Budget:
    protocol: Protocol
    train_tokens: int | None = None
    target_parameters: int | None = None
    parameter_tolerance: float | None = None
    train_seconds: float | None = None
    peak_allocated_cuda_bytes: int | None = None

    def __post_init__(self) -> None:
        required = {
            "tokens": {"train_tokens"},
            "parameters": {"train_tokens", "target_parameters"},
            "wall_time": {"train_seconds"},
            "peak_memory": {"train_tokens", "peak_allocated_cuda_bytes"},
        }.get(self.protocol)
        if required is None:
            raise ValueError(f"unknown budget protocol {self.protocol!r}")
        values = {
            "train_tokens": self.train_tokens,
            "target_parameters": self.target_parameters,
            "train_seconds": self.train_seconds,
            "peak_allocated_cuda_bytes": self.peak_allocated_cuda_bytes,
        }
        if {name for name, value in values.items() if value is not None} != required:
            raise ValueError(f"{self.protocol} protocol requires exactly {', '.join(sorted(required))}")
        for name, value in values.items():
            if value is None:
                continue
            if name == "train_seconds":
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            else:
                valid = type(value) is int and value > 0
            if not valid:
                raise ValueError(f"{name} must be positive and finite in its specified unit")
        tolerance = self.parameter_tolerance
        if tolerance is not None and (
            self.protocol != "parameters" or type(tolerance) not in (int, float)
            or not 0 <= tolerance < 1
        ):
            raise ValueError("parameter_tolerance is a fraction in [0, 1) for the parameters protocol")

    def matches_parameters(self, count: int) -> bool:
        target = self.target_parameters
        if target is None:
            return True
        fraction = self.parameter_tolerance if self.parameter_tolerance is not None else 0.05
        return abs(count - target) <= target * fraction

    def training_for(self, base: TrainingConfig, seed: int, context: int) -> TrainingConfig:
        return replace(
            base, seed=seed, shuffle_training=False, validation_context_length=context,
            max_steps=None, max_tokens=self.train_tokens, schedule_steps=base.schedule_horizon,
            max_train_seconds=self.train_seconds, max_peak_allocated_bytes=self.peak_allocated_cuda_bytes,
            early_stopping_patience=None,
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    model: DecoderConfig
    training: TrainingConfig

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", self.name):
            raise ValueError("candidate name must be a simple identifier of at most 64 characters")


@dataclass(frozen=True, slots=True)
class StudyConfig:
    validation_context_length: int
    seeds: tuple[int, ...] = (42,)
    probe_warmup_steps: int = 1
    probe_measured_steps: int = 1
    cuda_headroom_bytes: int = 0
    final_evaluation: bool = False

    def __post_init__(self) -> None:
        if type(self.final_evaluation) is not bool:
            raise ValueError("final_evaluation must be a boolean")
        if type(self.validation_context_length) is not int or self.validation_context_length < 1:
            raise ValueError("validation_context_length must be a positive integer")
        if type(self.cuda_headroom_bytes) is not int or self.cuda_headroom_bytes < 0:
            raise ValueError("cuda_headroom_bytes must be a nonnegative integer")
        if not self.seeds or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in self.seeds):
            raise ValueError("seeds must be nonempty unsigned 64-bit integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        self.profile_config()

    def profile_config(self) -> ProfileConfig:
        return ProfileConfig(self.probe_warmup_steps, self.probe_measured_steps)


def decoder_parameter_count(config: DecoderConfig) -> int:
    """Count trainable decoder parameters before allocating model tensors."""
    width = config.d_model
    kv_heads = config.num_heads if config.num_kv_heads is None else config.num_kv_heads
    kv_width = kv_heads * (width // config.num_heads)
    attention = 2 * (width + kv_width) * (width + 1)
    projections = 3 if config.feedforward == "swiglu" else 2
    ffn = projections * width * config.ffn_dim + (projections - 1) * config.ffn_dim + width
    norm = width if config.normalization == "rmsnorm" else 2 * width
    positions = config.context_length * width if config.position_encoding == "learned" else 0
    embeddings = config.vocab_size * width * (1 if config.tie_embeddings else 2)
    return embeddings + positions + config.num_layers * (attention + ffn + 2 * norm) + norm
