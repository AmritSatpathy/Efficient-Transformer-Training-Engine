"""Turn committed study artifacts into tables and publication-ready figures."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from .planner import _read_json, _write_json
from .results import SavedStudy, SavedTrial, load_study
from .selection import CandidateScore, Resource, pareto_frontier, score_candidates

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

type Curve = Literal["loss", "tokens", "time"]
type FigureKind = Curve | Literal["throughput", "memory"] | Resource


@dataclass(frozen=True, slots=True)
class TrialMetrics:
    record: dict[str, Any]
    updates: list[dict[str, Any]]


def _perplexity(cross_entropy: float) -> float | None:
    try:
        return math.exp(cross_entropy)
    except OverflowError:
        return None


def _metrics(root: Path, saved: SavedTrial) -> TrialMetrics:
    trial = saved.result
    record = asdict(trial)
    path = saved.attempt / "training" / "metrics.jsonl"
    updates = []
    if path.is_file():
        with path.open("rb") as file:
            updates = [json.loads(line) for line in file if line.endswith(b"\n")]
    last = updates[-1] if updates else {}
    validation = last.get("validation") or {}
    val_loss = trial.validation_cross_entropy
    if trial.status == "ok" and (
        not last or last["train_tokens"] != trial.scored_tokens
        or last["train_seconds"] != trial.training_seconds
        or validation.get("cross_entropy") != val_loss or validation.get("tokens") != trial.validation_tokens
    ):
        raise ValueError(f"metrics file does not match the accepted trial at {saved.attempt}")
    norms = [row["gradient_norm_before_clip"] for row in updates if row["gradient_norm_before_clip"] is not None]
    probe = saved.attempt / "probe.json"
    record.update(
        result_path=str((saved.attempt / "result.json").relative_to(root)),
        metrics_path=str(path.relative_to(root)) if path.is_file() else None,
        probe_path=str(probe.relative_to(root)) if probe.is_file() else None,
        training_loss=last.get("train_loss"),
        update_attempts=last.get("step", 0),
        skipped_updates=last.get("skipped_updates", 0),
        max_pre_clip_gradient_norm=max(norms, default=None),
        validation_perplexity=_perplexity(val_loss) if val_loss is not None else None,
        training_tokens_per_second=trial.scored_tokens / trial.training_seconds if trial.training_seconds > 0 else None,
    )
    return TrialMetrics(record, updates)


def _differences(study: SavedStudy, reference: str, other: str) -> dict[str, dict[str, list[Any]]]:
    left, right = asdict(study.candidates[reference]), asdict(study.candidates[other])
    return {
        group: {key: [value, right[group][key]] for key, value in left[group].items() if right[group][key] != value}
        for group in ("model", "training")
    }


def _contrasts(study: SavedStudy, metrics: list[TrialMetrics], reference: str) -> list[dict[str, Any]]:
    rows = {(row.result.candidate, row.result.seed): row.result for row in study.trials}
    reference_rows = {seed: rows[reference, seed] for seed in study.config.seeds}
    outcomes: dict[str, Counter[str]] = {name: Counter() for name in study.candidates}
    for measured in metrics:
        outcomes[measured.record["candidate"]][measured.record["status"]] += 1

    table = []
    for name in study.candidates:
        paired = []
        for seed, baseline in reference_rows.items():
            candidate = rows[name, seed]
            ref_loss, loss = baseline.validation_cross_entropy, candidate.validation_cross_entropy
            if baseline.status == candidate.status == "ok" and ref_loss is not None and loss is not None:
                paired.append({"seed": seed, "validation_cross_entropy_delta": loss - ref_loss})
        changes = [point["validation_cross_entropy_delta"] for point in paired]
        table.append({
            "candidate": name, "reference": reference, "settings_changed": _differences(study, reference, name),
            "attempted_seeds": len(study.config.seeds), "outcomes": dict(outcomes[name]),
            "paired_seeds": paired, "mean_validation_cross_entropy_delta": fmean(changes) if changes else None,
            "sample_sd_delta": stdev(changes) if len(changes) > 1 else None,
        })
    return table


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def _curves(figure: Figure, rows: list[TrialMetrics], kind: Curve) -> bool:
    axes = figure.subplots(1, 2) if kind == "loss" else [figure.subplots()]
    plotted = False
    names = list(dict.fromkeys(row.record["candidate"] for row in rows))
    for name, color in zip(names, ("#155e75", "#af321b", "#644293", "#247346", "#aa6a0b", "#485563"), strict=False):
        first = True
        for row in rows:
            if row.record["candidate"] != name:
                continue
            label = name if first else None
            updates = row.updates
            validation = [point for point in updates if point["validation"] is not None]
            if kind == "loss":
                training = [point for point in updates if point["train_loss"] is not None]
                axes[0].plot([p["train_tokens"] for p in training], [p["train_loss"] for p in training],
                             color=color, alpha=0.7, label=label)
                axes[1].plot([p["train_tokens"] for p in validation], [p["validation"]["cross_entropy"] for p in validation],
                             color=color, marker=".", alpha=0.7, label=label)
            else:
                key = "train_seconds" if kind == "time" else "train_tokens"
                points = [(p[key], p["validation"]["perplexity"]) for p in validation]
                points = [(x, y) for x, y in points if y is not None]
                if not points:
                    continue
                axes[0].plot(*zip(*points), color=color, marker=".", alpha=0.7, label=label)
            first = False
            plotted = True
    if kind == "loss":
        axes[0].set(title="Training", ylabel="Cross-entropy")
        axes[1].set(title="Development validation", ylabel="Cross-entropy")
    else:
        axes[0].set(ylabel="Development perplexity")
    for ax in axes:
        ax.set_xlabel("Active training time (seconds)" if kind == "time" else "Training targets scored")
        if plotted:
            ax.legend(fontsize=8)
    return plotted


def _resource_plot(ax: Axes, scores: list[CandidateScore], resource: Resource) -> bool:
    frontier = set(pareto_frontier(scores, resource))
    labels = {
        "estimated_matmul_flops": ("Estimated training matmul FLOPs (millions)", 1_000_000),
        "peak_allocated_cuda_bytes": ("Peak allocated CUDA memory (MiB)", 2**20),
        "training_seconds": ("Mean active training time (seconds)", 1),
    }
    axis_label, scale = labels[resource]
    points = [(getattr(score, resource) / scale, score) for score in scores if getattr(score, resource) is not None]
    if not points:
        return False
    for is_frontier, label, color in [(True, "Pareto frontier", "#155e75"), (False, "Other feasible arms", "#7b8793")]:
        subset = [(x, s) for x, s in points if (s.candidate in frontier) == is_frontier]
        if subset:
            ax.scatter([x for x, _ in subset], [s.validation_cross_entropy for _, s in subset],
                       label=label, color=color)
    ax.legend(fontsize=8)
    ax.set(xlabel=axis_label, ylabel="Mean final validation cross-entropy")
    return True


def _context_cohort(study: SavedStudy, reference: str) -> list[str]:
    base = study.candidates[reference]
    targets = base.model.context_length * base.training.micro_batch_size * base.training.accumulation_steps
    return [
        name for name, arm in study.candidates.items()
        if replace(arm.model, context_length=base.model.context_length) == base.model
        and replace(arm.training, micro_batch_size=base.training.micro_batch_size,
                    accumulation_steps=base.training.accumulation_steps) == base.training
        and arm.model.context_length * arm.training.micro_batch_size * arm.training.accumulation_steps == targets
        and (name == reference or arm.model.context_length != base.model.context_length)
    ]


def _figures(
    directory: Path, study: SavedStudy, metrics: list[TrialMetrics], scores: list[CandidateScore], reference: str,
) -> tuple[list[str], dict[str, str]]:
    try:
        from matplotlib.figure import Figure
    except ModuleNotFoundError as error:
        raise ValueError("plots require the uv analysis dependency group") from error

    names = {reference, "conventional", "modern", "system_optimized", "combined", study.selected}
    accepted = [row for row in metrics if row.record["status"] == "ok"]
    curves = [row for row in accepted if row.record["candidate"] in names]
    context_cohort = _context_cohort(study, reference)
    plots = []
    missing = {}
    specs: list[tuple[str, str, FigureKind]] = [
        ("loss.svg", "Training and validation loss", "loss"),
        ("perplexity-tokens.svg", "Validation perplexity versus targets", "tokens"),
        ("perplexity-time.svg", "Validation perplexity versus active time", "time"),
        ("throughput-context.svg", "Training throughput by context", "throughput"),
        ("memory-model-size.svg", "Peak CUDA memory by model size", "memory"),
        ("pareto-compute.svg", "Quality and estimated compute", "estimated_matmul_flops"),
        ("pareto-memory.svg", "Quality and CUDA memory", "peak_allocated_cuda_bytes"),
    ]
    for filename, title, kind in specs:
        figure = Figure(figsize=(9 if kind == "loss" else 7, 4), layout="constrained")
        figure.suptitle(f"{title} · {study.budget.protocol}")
        if kind in ("loss", "tokens", "time"):
            plotted = _curves(figure, curves, kind)
        else:
            ax = figure.subplots()
            if kind == "throughput":
                points = [
                    (study.candidates[row.record["candidate"]].model.context_length, row.record["training_tokens_per_second"])
                    for row in accepted
                    if row.record["candidate"] in context_cohort and row.record["training_tokens_per_second"] is not None
                ]
                plotted = bool(points)
                if plotted:
                    ax.scatter(*zip(*points), color="#155e75", alpha=0.6)
                ax.set(xlabel="Training context (tokens)", ylabel="Scored targets per active second")
                ax.set_xticks(sorted({x for x, _ in points}))
            elif kind == "memory":
                plotted = False
                for key, label, color in [
                    ("peak_allocated_cuda_bytes", "Allocated", "#155e75"),
                    ("peak_reserved_cuda_bytes", "Reserved", "#af321b"),
                ]:
                    points = [(r.record["parameters"], r.record[key] / 2**20) for r in accepted if r.record[key] is not None]
                    if points:
                        ax.scatter(*zip(*points), label=label, color=color, alpha=0.65)
                        plotted = True
                if plotted:
                    ax.legend()
                ax.set(xlabel="Trainable parameters", ylabel="Peak CUDA memory (MiB)")
            else:
                plotted = _resource_plot(ax, scores, kind)
        if plotted:
            figure.savefig(directory / filename)
            plots.append(filename)
        else:
            missing[filename] = ("no eligible CUDA measurements" if kind in ("memory", "peak_allocated_cuda_bytes")
                                 else "no accepted trial data for this figure")
    return plots, missing


def write_report(root: Path, output: Path, *, reference: str | None = None) -> dict[str, Any]:
    """Write per-trial metrics, paired changes, costs and plots for one protocol."""
    study = load_study(root)
    if reference is None:
        reference = "conventional" if "conventional" in study.candidates else next(iter(study.candidates))
    if reference not in study.candidates:
        raise ValueError(f"unknown reference candidate {reference!r}")
    if output.exists():
        raise FileExistsError(f"report output already exists: {output}")
    metrics = [_metrics(study.root, saved) for saved in study.trials]
    contrasts = _contrasts(study, metrics, reference)
    scores = score_candidates((r.result for r in study.trials), study.config.seeds)
    heldout_path = study.root / "heldout" / "summary.json"
    heldout = _read_json(heldout_path) if heldout_path.is_file() else None
    if heldout is not None and (heldout["candidate"] != study.selected or heldout["protocol"] != study.budget.protocol):
        raise ValueError("held-out result disagrees with the study selection")
    failed = [row.record for row in metrics if row.record["status"] != "ok"]
    report = {
        "study_directory": str(study.root), "plan": "plan.json", "summary": "summary.json",
        "protocol": asdict(study.budget), "environment": study.plan["environment"],
        "dataset_identity": study.plan["dataset_manifest"]["identity"],
        "seeds": study.config.seeds, "selected_candidate": study.selected, "reference": reference,
        "search_cost": study.summary["search_cost"],
        "failed_trials_cost": {
            "probe_seconds": math.fsum(row["probe_seconds"] for row in failed),
            "probe_scored_tokens": sum(row["probe_scored_tokens"] for row in failed),
            "training_wall_seconds": math.fsum(row["training_wall_seconds"] for row in failed),
            "training_scored_tokens": sum(row["scored_tokens"] for row in failed),
        },
        "outcomes": dict(Counter(row.record["status"] for row in metrics)),
        "candidate_scores": [asdict(score) for score in scores],
        "pareto_frontiers": {resource: pareto_frontier(scores, resource) for resource in
                             ("estimated_matmul_flops", "training_seconds", "peak_allocated_cuda_bytes")},
        "trials": [row.record for row in metrics], "ablations": contrasts,
        "throughput_context_candidates": _context_cohort(study, reference),
        "heldout": heldout, "heldout_path": str(heldout_path.relative_to(study.root)) if heldout else None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        plots, missing = _figures(stage, study, metrics, scores, reference)
        report["figures"] = plots
        report["unavailable_figures"] = missing
        _write_csv(stage / "trials.csv", report["trials"])
        _write_csv(stage / "ablations.csv", contrasts)
        _write_json(stage / "report.json", report)
        stage.rename(output)
    return report
