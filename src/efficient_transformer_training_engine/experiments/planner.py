"""Sequential feasibility, training, and restart for bounded candidate studies."""

import json
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Literal

import torch
from filelock import FileLock

from ..data import PreparedData
from ..profiling import ProfileResult, profile_training
from ..profiling.benchmark import hardware_snapshot, is_out_of_memory
from ..profiling.metrics import estimated_training_flops
from ..training import TrainingConfig, train
from ..training.checkpoint import resolve_device
from ..training.precision import resolve_precision
from .config import Budget, Candidate, Protocol, StudyConfig, decoder_parameter_count
from .selection import CandidateScore, TrialResult, pareto_frontier, score_candidates, select_candidate

_STUDY_FORMAT = 1


@dataclass(slots=True)
class SearchCost:
    probe_seconds: float = 0.0
    probe_scored_tokens: int = 0
    training_wall_seconds: float = 0.0
    training_scored_tokens: int = 0
    interrupted_attempts: int = 0
    interrupted_logged_training_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class StudyResult:
    protocol: Protocol
    trials: list[TrialResult]
    candidates: list[CandidateScore]
    selected_candidate: str | None
    compute_frontier: list[str]
    time_frontier: list[str]
    memory_frontier: list[str]
    search_cost: SearchCost


def _write_json(path: Path, payload: object) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as temporary:
        stage = Path(temporary.name)
    try:
        stage.write_text(text, encoding="utf-8")
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _last_update(directory: Path) -> dict[str, Any]:
    path = directory / "metrics.jsonl"
    if not path.exists():
        return {}
    with path.open("rb") as file:
        for row in reversed(deque(file, maxlen=2)):
            if row.endswith(b"\n"):
                return json.loads(row)
    return {}


def _check_matrix(data: PreparedData, candidates: tuple[Candidate, ...]) -> None:
    if not candidates or len({candidate.name for candidate in candidates}) != len(candidates):
        raise ValueError("the study needs at least one candidate and unique candidate names")
    if len({(c.training.device, c.training.eval_batch_size) for c in candidates}) != 1:
        raise ValueError("all candidates need the same device and validation batch size")
    if any(c.model.vocab_size != data.manifest["vocab_size"] for c in candidates):
        raise ValueError("all candidates must use the prepared tokenizer vocabulary")


def _environment(device_name: str) -> dict[str, object]:
    try:
        device = resolve_device(device_name)
    except ValueError as error:
        return {"device": device_name, "unavailable": str(error), "torch": str(torch.__version__)}
    hardware = hardware_snapshot(device)
    del hardware["cuda_free_bytes_at_start"]
    return hardware


def _release_cache(device: torch.device) -> None:
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def _probe_limit(
    probe: ProfileResult, budget: Budget, study: StudyConfig, free_cuda_bytes: int | None,
) -> str | None:
    cap = budget.peak_allocated_cuda_bytes
    peak = probe.probe_peak_allocated_cuda_bytes
    if cap is not None:
        if peak is None:
            return "peak-memory protocol requires a measured CUDA allocation peak"
        if peak > cap:
            return f"probe allocated peak {peak} bytes exceeds CUDA cap {cap} bytes"
    reserved = probe.probe_peak_reserved_cuda_bytes
    if free_cuda_bytes is not None and reserved is not None:
        available = max(0, free_cuda_bytes - study.cuda_headroom_bytes)
        if reserved > available:
            return f"probe reserved {reserved} bytes with {available} bytes available after headroom"
    if budget.train_seconds is not None and probe.measurements is not None:
        estimate = probe.measurements.elapsed_seconds / probe.profile.measured_steps
        if estimate > budget.train_seconds:
            return "mean probe update exceeds the wall-time budget"
    return None


def _training_limit(result: TrialResult, budget: Budget, validation_targets: int) -> str | None:
    cap = budget.peak_allocated_cuda_bytes
    peak = result.peak_allocated_cuda_bytes
    if cap is not None:
        if peak is None:
            return "peak-memory protocol requires a measured training allocation peak"
        if peak > cap:
            return f"training allocated peak {peak} bytes exceeds CUDA cap {cap} bytes"
    if budget.train_seconds is not None and result.training_seconds > budget.train_seconds:
        return "completed update overran the wall-time budget"
    if budget.train_tokens is not None and result.scored_tokens != budget.train_tokens:
        return "trial did not score the exact training-token budget"
    if not budget.matches_parameters(result.parameters):
        return "trial parameters are outside the allowed band"
    if result.validation_cross_entropy is None or result.validation_tokens != validation_targets:
        return "trial has no final score on the common validation target set"
    return None


def _trial(
    data: PreparedData, candidate: Candidate, seed: int, training: TrainingConfig, budget: Budget,
    study: StudyConfig, run_dir: Path, attempt: Path,
) -> TrialResult:
    model = candidate.model
    count = decoder_parameter_count(model)
    initial = TrialResult(candidate.name, seed, "rejected", "setup", count)
    if study.validation_context_length > model.context_length:
        return replace(initial, reason="candidate context is shorter than the shared validation context")
    if not budget.matches_parameters(count):
        return replace(initial, reason="candidate parameters are outside the allowed band")
    try:
        device = resolve_device(training.device)
        precision = resolve_precision(
            training.precision, device, allow_fallback=training.allow_precision_fallback,
        )
    except ValueError as error:
        return replace(initial, reason=str(error))
    if budget.peak_allocated_cuda_bytes is not None and device.type != "cuda":
        return replace(initial, reason="peak-memory protocol requires measurable CUDA memory")

    initial = replace(initial, effective_precision=precision.mode)
    started = perf_counter()
    failure = None
    try:
        probe = profile_training(
            data, model, training, study.profile_config(), collect_attention_trace=False
        )
    except FloatingPointError as error:
        failure = replace(initial, stage="probe", reason=str(error))
    except RuntimeError as error:
        if not is_out_of_memory(error):
            raise
        failure = replace(initial, status="oom", stage="probe", reason=str(error))
    finally:
        _release_cache(device)
    probe_seconds = perf_counter() - started
    if failure is not None:
        return replace(failure, probe_seconds=probe_seconds)
    _write_json(attempt / "probe.json", {"elapsed_seconds": probe_seconds, "report": asdict(probe)})
    measured = replace(
        initial, stage="probe", probe_seconds=probe_seconds, probe_scored_tokens=probe.probe_scored_tokens,
    )
    if probe.status == "oom":
        return replace(measured, status="oom", reason=str(probe.oom))
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
    else:
        free = None
    rejection = _probe_limit(probe, budget, study, free)
    if rejection is not None:
        return replace(
            measured, reason=rejection, peak_allocated_cuda_bytes=probe.probe_peak_allocated_cuda_bytes,
            peak_reserved_cuda_bytes=probe.probe_peak_reserved_cuda_bytes,
        )

    training_dir = attempt / "training"
    peak_allocated = peak_reserved = None
    status: Literal["ok", "rejected", "oom"] = "ok"
    reason = None
    checkpoint = None
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        outcome = train(data, model, training, training_dir)
        checkpoint = str(outcome.checkpoint.relative_to(run_dir))
        del outcome
    except FloatingPointError as error:
        status, reason = "rejected", str(error)
    except RuntimeError as error:
        if not is_out_of_memory(error):
            raise
        status, reason = "oom", str(error)
    finally:
        if device.type == "cuda":
            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
        _release_cache(device)
    elapsed = perf_counter() - started
    last = _last_update(training_dir)
    validation = last.get("validation") or {}
    positions = last.get("train_input_positions", 0)
    trial = replace(
        measured, status=status, stage="training", reason=reason, training_wall_seconds=elapsed,
        training_seconds=last.get("train_seconds", 0.0), scored_tokens=last.get("train_tokens", 0),
        estimated_matmul_flops=estimated_training_flops(
            model, positions // model.context_length, model.context_length,
            activation_checkpointing=training.activation_checkpointing,
        ),
        peak_allocated_cuda_bytes=peak_allocated, peak_reserved_cuda_bytes=peak_reserved,
        validation_cross_entropy=validation.get("cross_entropy"), validation_tokens=validation.get("tokens"),
    )
    if trial.status != "ok":
        return trial
    rejection = _training_limit(trial, budget, data.manifest["splits"]["validation"]["tokens"] - 1)
    if rejection is not None:
        return replace(trial, status="rejected", reason=rejection)
    return replace(trial, stage="complete", checkpoint=checkpoint)


def _charge_interrupted(cost: SearchCost, attempt: Path) -> None:
    cost.interrupted_attempts += 1
    probe_path = attempt / "probe.json"
    if probe_path.exists():
        payload = _read_json(probe_path)
        cost.probe_seconds += payload["elapsed_seconds"]
        cost.probe_scored_tokens += payload["report"]["probe_scored_tokens"]
    last = _last_update(attempt / "training")
    cost.training_scored_tokens += last.get("train_tokens", 0)
    cost.interrupted_logged_training_seconds += last.get("train_seconds", 0.0)


def _run_or_reuse_trial(
    data: PreparedData, candidate: Candidate, seed: int, budget: Budget,
    study: StudyConfig, run_dir: Path, cost: SearchCost,
) -> TrialResult:
    directory = run_dir / "trials" / candidate.name / str(seed)
    attempts = sorted(directory.glob("attempt-*"), key=lambda path: int(path.name.split("-")[1]))
    for previous in attempts:
        result_path = previous / "result.json"
        if result_path.is_file():
            trial = TrialResult(**_read_json(result_path))
            if (trial.candidate, trial.seed) != (candidate.name, seed):
                raise ValueError(f"trial identity mismatch in {result_path}")
            return trial
        _charge_interrupted(cost, previous)
    number = 1 if not attempts else int(attempts[-1].name.split("-")[1]) + 1
    attempt = directory / f"attempt-{number:04d}"
    attempt.mkdir(parents=True, exist_ok=False)
    training = budget.training_for(candidate.training, seed, study.validation_context_length)
    trial = _trial(data, candidate, seed, training, budget, study, run_dir, attempt)
    _write_json(attempt / "result.json", asdict(trial))
    return trial


def run_study(
    data: PreparedData, candidates: tuple[Candidate, ...], budget: Budget,
    study: StudyConfig, run_dir: Path,
) -> StudyResult:
    """Run or restart a study, reusing only committed terminal trial records."""
    _check_matrix(data, candidates)
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(run_dir / ".study.lock", timeout=0):
        plan_path = run_dir / "plan.json"
        plan = {
            "format": _STUDY_FORMAT,
            "study": asdict(study),
            "budget": asdict(budget),
            "dataset_manifest": data.manifest,
            "environment": _environment(candidates[0].training.device),
            "candidates": [asdict(candidate) for candidate in candidates],
        }
        if not study.final_evaluation:
            # Screening plans use the original M9 serialization for exact resume checks.
            del plan["study"]["final_evaluation"]
        if plan_path.exists():
            if _read_json(plan_path) != json.loads(json.dumps(plan)):
                raise ValueError("study directory already contains a different plan, dataset, or environment")
        else:
            if (run_dir / "trials").exists():
                raise ValueError("study directory has trial files without a plan")
            _write_json(plan_path, plan)

        cost = SearchCost()
        trials = []
        for candidate in candidates:
            for seed in study.seeds:
                trial = _run_or_reuse_trial(data, candidate, seed, budget, study, run_dir, cost)
                trials.append(trial)
                cost.probe_seconds += trial.probe_seconds
                cost.probe_scored_tokens += trial.probe_scored_tokens
                cost.training_wall_seconds += trial.training_wall_seconds
                cost.training_scored_tokens += trial.scored_tokens

        scores = score_candidates(trials, study.seeds)
        selected = select_candidate(scores)
        result = StudyResult(
            budget.protocol, trials, scores, selected.candidate if selected is not None else None,
            pareto_frontier(scores, "estimated_matmul_flops"),
            pareto_frontier(scores, "training_seconds"),
            pareto_frontier(scores, "peak_allocated_cuda_bytes"),
            cost,
        )
        _write_json(run_dir / "summary.json", asdict(result))
        return result
