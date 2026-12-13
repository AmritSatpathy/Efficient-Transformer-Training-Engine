"""Read a completed study and resolve its committed trial records."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..model import DecoderConfig
from ..training import TrainingConfig
from .config import Budget, Candidate, StudyConfig
from .planner import _STUDY_FORMAT, _read_json
from .selection import TrialResult, score_candidates, select_candidate


@dataclass(frozen=True, slots=True)
class SavedTrial:
    result: TrialResult
    attempt: Path


@dataclass(frozen=True, slots=True)
class SavedStudy:
    root: Path
    plan: dict[str, Any]
    summary: dict[str, Any]
    config: StudyConfig
    budget: Budget
    candidates: dict[str, Candidate]
    trials: list[SavedTrial]
    selected: str | None


def load_study(root: Path) -> SavedStudy:
    root = root.resolve()
    plan = _read_json(root / "plan.json")
    summary = _read_json(root / "summary.json")
    if plan.get("format") != _STUDY_FORMAT:
        raise ValueError("unsupported study format")
    config = StudyConfig(**{**plan["study"], "seeds": tuple(plan["study"]["seeds"])})
    budget = Budget(**plan["budget"])
    candidates = {
        row["name"]: Candidate(row["name"], DecoderConfig(**row["model"]), TrainingConfig(**row["training"]))
        for row in plan["candidates"]
    }
    trials = []
    expected = {(name, seed) for name in candidates for seed in config.seeds}
    observed = set()
    for row in summary["trials"]:
        trial = TrialResult(**row)
        key = (trial.candidate, trial.seed)
        if key not in expected or key in observed:
            raise ValueError(f"unexpected or duplicate trial {key} in study summary")
        observed.add(key)
        records = sorted((root / "trials" / trial.candidate / str(trial.seed)).glob("attempt-*/result.json"))
        if len(records) != 1 or _read_json(records[0]) != row:
            raise ValueError(f"summary does not match the committed trial {key}")
        trials.append(SavedTrial(trial, records[0].parent))
    if expected != observed or summary["protocol"] != budget.protocol:
        raise ValueError("study summary does not cover the declared matrix and protocol")
    winner = select_candidate(score_candidates((trial.result for trial in trials), config.seeds))
    selected = winner.candidate if winner is not None else None
    if summary["selected_candidate"] != selected:
        raise ValueError("summary selection disagrees with final validation results")
    return SavedStudy(root, plan, summary, config, budget, candidates, trials, selected)
