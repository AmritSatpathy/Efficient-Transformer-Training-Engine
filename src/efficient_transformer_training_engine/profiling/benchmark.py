"""Bounded, warmed profiling of the real training update path."""

import platform
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import torch
from torch.profiler import ProfilerActivity

from ..data import PreparedData
from ..data.packing import Sample
from ..data.pipeline import Manifest
from ..model import DecoderConfig
from ..training.checkpoint import resolve_device
from ..training.config import Precision, TrainingConfig
from ..training.engine import TrainingState, UpdatePhase, _epoch_batches, _Trainer
from ..training.precision import resolve_precision
from .metrics import attention_evidence, estimated_training_flops, tensor_bytes


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    warmup_steps: int = 2
    measured_steps: int = 3

    def __post_init__(self) -> None:
        for name in ("warmup_steps", "measured_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class Measurements:
    phase_timing: Literal["cpu_wall_clock", "cuda_events"]
    forward_ms_per_update: float
    backward_ms_per_update: float
    optimizer_ms_per_update: float
    data_ms_per_update: float
    elapsed_seconds: float
    training_tokens_per_second: float
    scored_tokens: int
    input_positions: int
    skipped_updates: int
    peak_allocated_cuda_bytes: int | None
    peak_reserved_cuda_bytes: int | None
    parameter_bytes: int
    optimizer_state_bytes: int
    estimated_training_matmul_flops: int


@dataclass(frozen=True, slots=True)
class AttentionTrace:
    backends: list[str]
    operators: list[str]
    activities: list[str]
    batch_shapes: list[tuple[int, int]]


@dataclass(slots=True)
class ProfileResult:
    status: Literal["ok", "oom"]
    model: DecoderConfig
    training: TrainingConfig
    profile: ProfileConfig
    hardware: dict[str, object]
    dataset_manifest: Manifest
    effective_precision: Precision
    precision_fallback_reason: str | None
    measurements: Measurements | None = None
    attention: AttentionTrace | None = None
    oom: dict[str, str] | None = None
    completed_probe_updates: int = 0
    probe_scored_tokens: int = 0
    probe_peak_allocated_cuda_bytes: int | None = None
    probe_peak_reserved_cuda_bytes: int | None = None


class _PhaseClock:
    def __init__(self, device: torch.device) -> None:
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self.milliseconds: dict[UpdatePhase, float] = {"forward": 0, "backward": 0, "optimizer": 0}
        self.events: list[tuple[UpdatePhase, torch.cuda.Event, torch.cuda.Event]] = []
        self.active_phase: UpdatePhase | None = None

    @contextmanager
    def measure(self, phase: UpdatePhase) -> Iterator[None]:
        self.active_phase = phase
        if self.stream is None:
            start = perf_counter()
            yield
            self.milliseconds[phase] += (perf_counter() - start) * 1_000
        else:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(self.stream)
            yield
            end_event.record(self.stream)
            self.events.append((phase, start_event, end_event))
        self.active_phase = None

    def collect(self) -> None:
        # The training update synchronizes the selected CUDA device before returning.
        for phase, start, end in self.events:
            self.milliseconds[phase] += start.elapsed_time(end)
        self.events.clear()


def hardware_snapshot(device: torch.device) -> dict[str, object]:
    cuda = device.type == "cuda"
    free, total = torch.cuda.mem_get_info(device) if cuda else (None, None)
    return {
        "device": str(device),
        "name": torch.cuda.get_device_name(device) if cuda else platform.machine(),
        "compute_capability": torch.cuda.get_device_capability(device) if cuda else None,
        "cuda_free_bytes_at_start": free,
        "cuda_total_bytes": total,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
    }


def _batches(trainer: _Trainer) -> Generator[tuple[Sample, ...], None, None]:
    cursor = TrainingState()
    while True:
        loader = _epoch_batches(trainer.train_data, trainer.config, cursor)
        yield from batched(loader, trainer.config.accumulation_steps)
        cursor.epoch += 1


def _batch_shapes(group: tuple[Sample, ...]) -> list[tuple[int, int]]:
    return [(sample.inputs.size(0), sample.inputs.size(1)) for sample in group]


def _trace_attention(
    trainer: _Trainer, group: tuple[Sample, ...], trace_path: Path | None
) -> tuple[AttentionTrace, int]:
    activities = [ProfilerActivity.CPU]
    if trainer.device.type == "cuda" and ProfilerActivity.CUDA in torch.profiler.supported_activities():
        activities.append(ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as trace:
        update = trainer.update(group, trainer.config.learning_rate)
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace.export_chrome_trace(str(trace_path))
    backends, operators = attention_evidence(row.key for row in trace.key_averages())
    if trainer.model.config.attention_backend == "reference":
        backends = ["reference"]
    evidence = AttentionTrace(backends, operators, [activity.name for activity in activities], _batch_shapes(group))
    return evidence, update.tokens


def is_out_of_memory(error: RuntimeError) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or any(
        marker in str(error) for marker in ("CUDA out of memory", "DefaultCPUAllocator: can't allocate memory")
    )


def profile_training(
    data: PreparedData,
    model: DecoderConfig,
    training: TrainingConfig,
    profile: ProfileConfig = ProfileConfig(),
    *,
    trace_path: Path | None = None,
    collect_attention_trace: bool = True,
) -> ProfileResult:
    """Warm and measure bounded updates, then trace one separate representative update."""
    if model.vocab_size != data.manifest["vocab_size"]:
        raise ValueError("model vocabulary size must match the prepared tokenizer")
    if trace_path is not None and trace_path.exists():
        raise FileExistsError(f"trace path already exists: {trace_path}")
    if trace_path is not None and not collect_attention_trace:
        raise ValueError("trace export requires collecting attention dispatch")
    device = resolve_device(training.device)
    precision = resolve_precision(
        training.precision, device, allow_fallback=training.allow_precision_fallback
    )
    result = ProfileResult(
        "ok", model, training, profile, hardware_snapshot(device), data.manifest,
        precision.mode, precision.fallback_reason,
    )
    cuda = device.type == "cuda"
    stage = "setup"
    clock = None
    trainer = None
    batches = None
    try:
        # Profiling uses a fixed rate and its own budget while keeping epoch boundaries.
        settings = replace(training, max_tokens=None, max_steps=training.schedule_horizon)
        with TemporaryDirectory(prefix="ette-profile-") as scratch:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            trainer = _Trainer(data, model, settings, Path(scratch), device, precision)
            batches = _batches(trainer)
            stage = "warmup"
            for _ in range(profile.warmup_steps):
                update = trainer.update(next(batches), settings.learning_rate)
                result.completed_probe_updates += 1
                result.probe_scored_tokens += update.tokens
            stage = "measurement"
            clock = _PhaseClock(device)
            if cuda:
                result.probe_peak_allocated_cuda_bytes = torch.cuda.max_memory_allocated(device)
                result.probe_peak_reserved_cuda_bytes = torch.cuda.max_memory_reserved(device)
                torch.cuda.reset_peak_memory_stats(device)

            elapsed = data_seconds = 0.0
            tokens = positions = flops = skips = 0
            for _ in range(profile.measured_steps):
                started = perf_counter()
                group = next(batches)
                data_seconds += perf_counter() - started
                update = trainer.update(group, settings.learning_rate, measure_phase=clock.measure)
                elapsed += perf_counter() - started
                clock.collect()
                tokens += update.tokens
                result.completed_probe_updates += 1
                result.probe_scored_tokens += update.tokens
                skips += int(update.skipped)
                for batch, length in _batch_shapes(group):
                    positions += batch * length
                    flops += estimated_training_flops(
                        model, batch, length, activation_checkpointing=training.activation_checkpointing
                    )

            steps = profile.measured_steps
            result.measurements = Measurements(
                phase_timing="cuda_events" if cuda else "cpu_wall_clock",
                forward_ms_per_update=clock.milliseconds["forward"] / steps,
                backward_ms_per_update=clock.milliseconds["backward"] / steps,
                optimizer_ms_per_update=clock.milliseconds["optimizer"] / steps,
                data_ms_per_update=1_000 * data_seconds / steps,
                elapsed_seconds=elapsed,
                training_tokens_per_second=tokens / elapsed,
                scored_tokens=tokens,
                input_positions=positions,
                skipped_updates=skips,
                peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                peak_reserved_cuda_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
                parameter_bytes=sum(tensor_bytes(param) for param in trainer.model.parameters()),
                optimizer_state_bytes=tensor_bytes(trainer.optimizer.state),
                estimated_training_matmul_flops=flops,
            )
            if cuda:
                result.probe_peak_allocated_cuda_bytes = max(
                    result.probe_peak_allocated_cuda_bytes or 0, torch.cuda.max_memory_allocated(device)
                )
                result.probe_peak_reserved_cuda_bytes = max(
                    result.probe_peak_reserved_cuda_bytes or 0, torch.cuda.max_memory_reserved(device)
                )
            if collect_attention_trace:
                stage = "trace"
                result.attention, traced_tokens = _trace_attention(trainer, group, trace_path)
                result.completed_probe_updates += 1
                result.probe_scored_tokens += traced_tokens
    except RuntimeError as error:
        if not is_out_of_memory(error):
            raise
        result.status = "oom"
        result.oom = {"stage": stage, "message": str(error)}
        if clock is not None and clock.active_phase is not None:
            result.oom["phase"] = clock.active_phase

    if result.status == "oom" and cuda:
        if batches is not None:
            batches.close()
        del trainer
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return result
