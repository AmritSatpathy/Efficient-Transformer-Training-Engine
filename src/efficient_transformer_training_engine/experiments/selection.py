"""Deterministic selection among feasible trials with complete seed coverage."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

type Resource = Literal["estimated_matmul_flops", "training_seconds", "peak_allocated_cuda_bytes"]


@dataclass(frozen=True, slots=True)
class TrialResult:
    candidate: str
    seed: int
    status: Literal["ok", "rejected", "oom"]
    stage: Literal["setup", "probe", "training", "complete"]
    parameters: int
    reason: str | None = None
    effective_precision: str | None = None
    probe_seconds: float = 0.0
    probe_scored_tokens: int = 0
    training_wall_seconds: float = 0.0
    training_seconds: float = 0.0
    scored_tokens: int = 0
    estimated_matmul_flops: int = 0
    peak_allocated_cuda_bytes: int | None = None
    peak_reserved_cuda_bytes: int | None = None
    validation_cross_entropy: float | None = None
    validation_tokens: int | None = None
    checkpoint: str | None = None


@dataclass(frozen=True, slots=True)
class CandidateScore:
    candidate: str
    validation_cross_entropy: float
    estimated_matmul_flops: float
    training_seconds: float
    peak_allocated_cuda_bytes: int | None
    parameters: int


def score_candidates(results: Iterable[TrialResult], seeds: tuple[int, ...]) -> list[CandidateScore]:
    groups: dict[str, list[TrialResult]] = {}
    for trial in results:
        groups.setdefault(trial.candidate, []).append(trial)
    scores = []
    for candidate, trials in sorted(groups.items()):
        if len(trials) != len(seeds) or {trial.seed for trial in trials} != set(seeds):
            continue
        losses = [trial.validation_cross_entropy for trial in trials if trial.status == "ok"]
        finite = [loss for loss in losses if loss is not None and math.isfinite(loss)]
        if len(finite) != len(seeds):
            continue
        peaks = [trial.peak_allocated_cuda_bytes for trial in trials if trial.peak_allocated_cuda_bytes is not None]
        scores.append(CandidateScore(
            candidate=candidate, validation_cross_entropy=math.fsum(finite) / len(seeds),
            estimated_matmul_flops=math.fsum(trial.estimated_matmul_flops for trial in trials) / len(seeds),
            training_seconds=math.fsum(trial.training_seconds for trial in trials) / len(seeds),
            peak_allocated_cuda_bytes=max(peaks) if len(peaks) == len(seeds) else None,
            parameters=trials[0].parameters,
        ))
    return scores


def select_candidate(scores: Iterable[CandidateScore]) -> CandidateScore | None:
    return min(scores, key=lambda score: (
        score.validation_cross_entropy, score.estimated_matmul_flops, score.parameters, score.candidate
    ), default=None)


def pareto_frontier(scores: Iterable[CandidateScore], resource: Resource) -> list[str]:
    points = [(score.validation_cross_entropy, getattr(score, resource), score.candidate) for score in scores]
    measured = sorted(point for point in points if point[1] is not None)
    return [
        candidate for loss, cost, candidate in measured
        if not any(
            other_loss <= loss and other_cost <= cost and (other_loss < loss or other_cost < cost)
            for other_loss, other_cost, _ in measured
        )
    ]
