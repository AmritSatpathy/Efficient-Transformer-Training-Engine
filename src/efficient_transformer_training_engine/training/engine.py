"""Single-device FP32 and mixed-precision training for prepared data."""

import json
import math
import platform
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import BinaryIO, Literal

import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Subset

from .._constants import IGNORE_INDEX
from ..data import PackedDataset, PreparedData, make_loader
from ..data.packing import Sample
from ..model import DecoderConfig, DecoderLM, next_token_loss
from .checkpoint import (
    capture_rng,
    decoder_payload,
    read_checkpoint,
    resolve_device,
    restore_rng,
    seed_rng,
    write_checkpoint,
)
from .config import Precision, TrainingConfig, learning_rate_at
from .optimizers import build_optimizer
from .precision import PrecisionPolicy, resolve_precision, scaled_optimizer_step

StopReason = Literal[
    "max_steps", "max_tokens", "max_train_seconds", "max_peak_memory", "early_stopping", "paused"
]
type UpdatePhase = Literal["forward", "backward", "optimizer"]
type PhaseContext = Callable[[UpdatePhase], AbstractContextManager[None]]


def _unmeasured(_phase: UpdatePhase) -> AbstractContextManager[None]:
    return nullcontext()


@dataclass(slots=True)
class TrainingState:
    step: int = 0
    train_tokens: int = 0
    train_seconds: float = 0.0
    epoch: int = 0
    next_batch: int = 0
    best_step: int | None = None
    best_val_loss: float | None = None
    unimproved_validations: int = 0
    stop_reason: StopReason | None = None
    skipped_updates: int = 0
    input_positions: int = 0
    longest_update_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Evaluation:
    tokens: int
    cross_entropy: float
    perplexity: float | None


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: DecoderLM
    state: TrainingState
    reason: StopReason
    checkpoint: Path
    best_checkpoint: Path | None
    effective_precision: Precision = "fp32"
    precision_fallback_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _Update:
    tokens: int
    loss: float | None
    grad_norm: float | None
    skipped: bool = False
    loss_scale: float | None = None
    input_positions: int = 0


@torch.inference_mode()
def evaluate(model: DecoderLM, batches: Iterable[Sample]) -> Evaluation:
    """Compute validation metrics weighted by valid target count."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_tokens = 0
    try:
        for inputs, targets in batches:
            valid_tokens = int(targets.ne(IGNORE_INDEX).sum().item())
            if valid_tokens:
                logits = model(inputs.to(device))
                total_loss += next_token_loss(logits, targets.to(device), reduction="sum")
                total_tokens += valid_tokens
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError("validation data must contain a valid target")
    cross_entropy = total_loss.item() / total_tokens
    if not math.isfinite(cross_entropy):
        raise FloatingPointError("non-finite validation loss")
    try:
        perplexity = math.exp(cross_entropy)
    except OverflowError:
        perplexity = None
    return Evaluation(total_tokens, cross_entropy, perplexity)


def _within_budget(batches: tuple[Sample, ...], remaining: int | None) -> tuple[list[Sample], int]:
    selected = []
    total = 0
    for sample in batches:
        valid = sample.targets.ne(IGNORE_INDEX)
        count = int(valid.sum().item())
        if remaining is not None and count > remaining - total:
            count = remaining - total
            beyond_budget = valid.flatten().cumsum(0).reshape_as(valid) > count
            sample = Sample(sample.inputs, sample.targets.masked_fill(beyond_budget, IGNORE_INDEX))
        if count:
            selected.append(sample)
            total += count
        if total == remaining:
            break
    return selected, total


def _epoch_batches(
    dataset: PackedDataset, config: TrainingConfig, state: TrainingState
) -> DataLoader[Sample]:
    seed = (config.data_seed + state.epoch) % 2**64
    offset = state.next_batch * config.micro_batch_size
    order = (
        torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[offset:].tolist()
        if config.shuffle_training else range(offset, len(dataset))
    )
    return make_loader(
        Subset(dataset, order), batch_size=config.micro_batch_size, seed=seed
    )


class _Trainer:
    def __init__(
        self, data: PreparedData, model_config: DecoderConfig, config: TrainingConfig,
        run_dir: Path, device: torch.device, precision: PrecisionPolicy,
    ) -> None:
        self.data = data
        self.config = config
        self.run_dir = run_dir
        self.device = device
        self.precision = precision
        self.train_data = data.dataset("train", model_config.context_length)
        self.validation = make_loader(
            data.dataset("validation", config.validation_context_length or model_config.context_length),
            batch_size=config.eval_batch_size,
            seed=config.data_seed,
        )
        batch_size = config.micro_batch_size
        self.batches_per_epoch = (len(self.train_data) + batch_size - 1) // batch_size
        seed_rng(config.seed)
        self.model = DecoderLM(
            model_config, activation_checkpointing=config.activation_checkpointing
        ).to(self.device)
        self.optimizer = build_optimizer(self.model.parameters(), config)
        self.scaler = torch.amp.GradScaler(device.type, enabled=precision.mode == "fp16")
        self.state = TrainingState()

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / "last.pt"

    @property
    def best_checkpoint(self) -> Path | None:
        if self.state.best_step is None:
            return None
        return self.run_dir / f"best-{self.state.best_step:08d}.pt"

    def save(self, log_offset: int) -> None:
        write_checkpoint(self.checkpoint, {
            **decoder_payload(self.model, self.data),
            "training_config": asdict(self.config),
            "state": asdict(self.state),
            "optimizer": self.optimizer.state_dict(),
            "effective_precision": self.precision.mode,
            "grad_scaler": self.scaler.state_dict(),
            "rng": capture_rng(self.device),
            "log_offset": log_offset,
        })

    def restore(self) -> int:
        payload = read_checkpoint(self.checkpoint)
        saved_model = payload.get("model_config")
        saved_training = payload.get("training_config")
        if (
            not isinstance(saved_model, dict)
            or DecoderConfig(**saved_model) != self.model.config
            or not isinstance(saved_training, dict)
            or TrainingConfig(**saved_training) != self.config
            or payload.get("data_manifest") != self.data.manifest
        ):
            raise ValueError("resume requires the checkpoint's model, training config and data manifest")
        if payload.get("effective_precision", "fp32") != self.precision.mode:
            raise ValueError("runtime precision does not match the checkpoint's effective precision")
        state = TrainingState(**payload["state"])
        if not 0 <= state.next_batch < self.batches_per_epoch or state.epoch < 0 or state.step < 0:
            raise ValueError("checkpoint contains an invalid data cursor")
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.scaler.is_enabled():
            scaler_state = payload.get("grad_scaler")
            if not scaler_state:
                raise ValueError("scaled resume requires a saved GradScaler state")
            self.scaler.load_state_dict(scaler_state)
        self.state = state
        restore_rng(payload["rng"], self.device)
        return int(payload["log_offset"])

    def peak_memory_exceeded(self) -> bool:
        cap = self.config.max_peak_allocated_bytes
        return cap is not None and torch.cuda.max_memory_allocated(self.device) > cap

    def budget_stop(self) -> StopReason | None:
        if self.peak_memory_exceeded():
            return "max_peak_memory"
        if self.config.max_tokens is not None and self.state.train_tokens >= self.config.max_tokens:
            return "max_tokens"
        if self.config.max_steps is not None and self.state.step >= self.config.max_steps:
            return "max_steps"
        cap = self.config.max_train_seconds
        if cap is not None and (
            self.state.train_seconds >= cap
            or self.state.train_seconds + self.state.longest_update_seconds > cap
        ):
            return "max_train_seconds"
        return None

    def update(
        self, batches: tuple[Sample, ...], learning_rate: float, *,
        measure_phase: PhaseContext = _unmeasured,
    ) -> _Update:
        remaining = None if self.config.max_tokens is None else (
            self.config.max_tokens - self.state.train_tokens
        )
        selected, count = _within_budget(batches, remaining)
        if not count:
            raise ValueError("an optimizer update requires at least one valid target")
        self.optimizer.zero_grad(set_to_none=True)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        positions = 0
        for inputs, targets in selected:
            positions += inputs.numel()
            with measure_phase("forward"), self.precision.autocast(self.device):
                logits = self.model(inputs.to(self.device))
                loss = next_token_loss(logits, targets.to(self.device), reduction="sum")
            with measure_phase("backward"):
                self.scaler.scale(loss / count).backward()
                total_loss += loss.detach()
        with measure_phase("optimizer"):
            mean_loss = total_loss.item() / count
            finite_loss = math.isfinite(mean_loss)
            if self.scaler.is_enabled():
                grad_norm, skipped, scale = scaled_optimizer_step(
                    self.optimizer, self.model.parameters(), self.scaler,
                    max_grad_norm=self.config.max_grad_norm, finite_loss=finite_loss,
                )
                update = _Update(
                    count, mean_loss if finite_loss else None, grad_norm, skipped, scale, positions
                )
            else:
                if not finite_loss:
                    raise FloatingPointError("non-finite training loss")
                norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                update = _Update(count, mean_loss, norm.item(), input_positions=positions)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return update

    def validate(self) -> tuple[Evaluation, bool]:
        with PrecisionPolicy("fp32").autocast(self.device):
            result = evaluate(self.model, self.validation)
        if self.peak_memory_exceeded():
            return result, False
        best = self.state.best_val_loss
        improved = best is None or result.cross_entropy < best - self.config.early_stopping_min_delta
        if improved:
            self.state.best_val_loss = result.cross_entropy
            self.state.best_step = self.state.step
            self.state.unimproved_validations = 0
        else:
            self.state.unimproved_validations += 1
        return result, improved

    def run(self, log: BinaryIO, pause_after_step: int | None) -> StopReason:
        config, state = self.config, self.state
        if state.stop_reason is not None:
            return state.stop_reason
        if self.peak_memory_exceeded():
            state.stop_reason = "max_peak_memory"
            self.save(log.tell())
            return state.stop_reason
        self.model.train()
        while True:
            loader = _epoch_batches(self.train_data, config, state)
            started = perf_counter()
            for batches in batched(loader, config.accumulation_steps):
                step = state.step + 1
                rate = learning_rate_at(config, step)
                update = self.update(batches, rate)
                elapsed = perf_counter() - started
                epoch = state.epoch
                state.step = step
                state.train_tokens += update.tokens
                state.input_positions += update.input_positions
                state.skipped_updates += int(update.skipped)
                state.train_seconds += elapsed
                state.longest_update_seconds = max(state.longest_update_seconds, elapsed)
                state.next_batch += len(batches)
                if state.next_batch == self.batches_per_epoch:
                    state.epoch += 1
                    state.next_batch = 0

                state.stop_reason = self.budget_stop()
                validation, improved = None, False
                if state.stop_reason != "max_peak_memory" and (
                    step % config.validate_every == 0 or state.stop_reason is not None
                ):
                    validation, improved = self.validate()
                    patience = config.early_stopping_patience
                    if self.peak_memory_exceeded():
                        state.stop_reason = "max_peak_memory"
                    elif patience is not None and state.unimproved_validations >= patience:
                        state.stop_reason = state.stop_reason or "early_stopping"

                record = {
                    "step": step,
                    "epoch": epoch,
                    "learning_rate": rate,
                    "train_loss": update.loss,
                    "valid_tokens": update.tokens,
                    "train_tokens": state.train_tokens,
                    "train_input_positions": state.input_positions,
                    "gradient_norm_before_clip": update.grad_norm,
                    "optimizer_step_skipped": update.skipped,
                    "skipped_updates": state.skipped_updates,
                    "loss_scale": update.loss_scale,
                    "train_seconds": state.train_seconds,
                    "update_seconds": elapsed,
                    "tokens_per_second": update.tokens / elapsed,
                    "validation": asdict(validation) if validation is not None else None,
                    "best_step": state.best_step,
                    "stop_reason": state.stop_reason,
                }
                log.write((json.dumps(record, allow_nan=False) + "\n").encode("utf-8"))
                log.flush()
                if improved:
                    best = self.best_checkpoint
                    assert best is not None
                    write_checkpoint(best, decoder_payload(self.model, self.data))
                paused = step == pause_after_step
                if improved or step % config.checkpoint_every == 0 or paused or state.stop_reason:
                    self.save(log.tell())
                if state.stop_reason is not None:
                    return state.stop_reason
                if paused:
                    return "paused"
                started = perf_counter()


def train(
    data: PreparedData,
    model_config: DecoderConfig,
    config: TrainingConfig,
    run_dir: Path,
    *,
    resume: bool = False,
    pause_after_step: int | None = None,
) -> TrainingResult:
    """Run or resume training from the run directory's latest committed update."""
    if model_config.vocab_size != data.manifest["vocab_size"]:
        raise ValueError("model vocabulary size must match the prepared tokenizer")
    if (
        config.validation_context_length is not None
        and config.validation_context_length > model_config.context_length
    ):
        raise ValueError("validation context cannot exceed the model context length")
    if pause_after_step is not None and (type(pause_after_step) is not int or pause_after_step < 1):
        raise ValueError("pause_after_step must be a positive update number")
    device = resolve_device(config.device)
    if config.max_peak_allocated_bytes is not None and device.type != "cuda":
        raise ValueError("max_peak_allocated_bytes requires CUDA")
    precision = resolve_precision(config.precision, device, allow_fallback=config.allow_precision_fallback)
    if resume:
        if not run_dir.is_dir():
            raise ValueError(f"run directory does not exist: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    with FileLock(run_dir / ".train.lock", timeout=0):
        if config.max_peak_allocated_bytes is not None:
            torch.cuda.reset_peak_memory_stats(device)
        trainer = _Trainer(data, model_config, config, run_dir, device, precision)
        metrics_path = run_dir / "metrics.jsonl"
        if resume:
            offset = trainer.restore()
            if not 0 <= offset <= metrics_path.stat().st_size:
                raise ValueError("metrics file is shorter than the checkpoint's committed offset")
            if pause_after_step is not None and pause_after_step <= trainer.state.step:
                raise ValueError("pause_after_step must be greater than the completed update count")
        else:
            offset = 0
            metadata = {
                "model": asdict(model_config),
                "training": asdict(config),
                "data_manifest": data.manifest,
                "data_directory": str(data.directory),
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "device": str(trainer.device),
                "effective_precision": precision.mode,
                "precision_fallback_reason": precision.fallback_reason,
                "torch_threads": torch.get_num_threads(),
            }
            (run_dir / "run.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            metrics_path.touch(exist_ok=False)
            trainer.save(offset)
        with metrics_path.open("r+b") as log:
            log.seek(offset)
            log.truncate()
            reason = trainer.run(log, pause_after_step)
        return TrainingResult(
            trainer.model, trainer.state, reason, trainer.checkpoint, trainer.best_checkpoint,
            precision.mode, precision.fallback_reason,
        )
