"""Freeze a validation-selected candidate and score each declared seed once."""

from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from statistics import fmean
from typing import Any

from filelock import FileLock

from ..data import PreparedData, make_loader
from ..training.checkpoint import load_decoder
from ..training.engine import evaluate
from .planner import _read_json, _write_json
from .results import SavedStudy, load_study


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _freeze(study: SavedStudy, data: PreparedData) -> dict[str, Any]:
    if not study.config.final_evaluation:
        raise ValueError("held-out scoring must be declared with final_evaluation before the study starts")
    if data.manifest != study.plan["dataset_manifest"]:
        raise ValueError("prepared data manifest does not match the frozen study")
    if study.selected is None:
        raise ValueError("the study has no feasible validation-selected candidate")
    checkpoints = []
    for saved in study.trials:
        trial = saved.result
        if trial.candidate != study.selected:
            continue
        path = saved.attempt / "training" / "last.pt"
        if trial.status != "ok" or trial.checkpoint != str(path.relative_to(study.root)):
            raise ValueError("the selected trial does not reference its terminal training checkpoint")
        checkpoints.append({"seed": trial.seed, "path": trial.checkpoint, "sha256": _sha256(path)})
    return {
        "protocol": study.budget.protocol, "candidate": study.selected, "checkpoints": checkpoints,
        "plan_sha256": _sha256(study.root / "plan.json"), "summary_sha256": _sha256(study.root / "summary.json"),
        "dataset_manifest": data.manifest, "context_length": study.config.validation_context_length,
        "batch_size": study.candidates[study.selected].training.eval_batch_size,
        "split": "test", "device": "cpu", "precision": "fp32",
    }


def run_heldout(data: PreparedData, root: Path) -> dict[str, Any]:
    """Score the last checkpoint per seed with the study's common evaluation context."""
    root = root.resolve(strict=True)
    with FileLock(root / ".study.lock", timeout=0):
        study = load_study(root)
        frozen = _freeze(study, data)
        directory = root / "heldout"
        directory.mkdir(exist_ok=True)
        plan_path = directory / "selection.json"
        if plan_path.exists():
            if _read_json(plan_path) != frozen:
                raise ValueError("the frozen held-out selection or its checkpoints have changed")
        else:
            _write_json(plan_path, frozen)

        scores = []
        verified_stream = False
        targets = data.manifest["splits"]["test"]["tokens"] - 1
        for checkpoint in frozen["checkpoints"]:
            seed = checkpoint["seed"]
            result_path = directory / f"{seed}.json"
            if result_path.exists():
                saved = _read_json(result_path)
                if saved["status"] != "scored":
                    raise ValueError(f"held-out scoring for seed {seed} may have started and cannot be retried")
                if saved["seed"] != seed or saved["checkpoint"] != checkpoint or saved["tokens"] != targets:
                    raise ValueError(f"held-out result for seed {seed} disagrees with the frozen selection")
                scores.append(saved)
                continue
            if not verified_stream:
                if _sha256(data.directory / "test.bin") != data.manifest["splits"]["test"]["token_sha256"]:
                    raise ValueError("held-out token stream checksum does not match the prepared manifest")
                verified_stream = True
            model = load_decoder(root / checkpoint["path"], data)
            if model.config != study.candidates[frozen["candidate"]].model:
                raise ValueError("checkpoint model configuration disagrees with the selected trial")
            loader = make_loader(
                data.dataset("test", frozen["context_length"]), batch_size=frozen["batch_size"], seed=seed,
            )
            pending = {"seed": seed, "checkpoint": checkpoint, "status": "started"}
            _write_json(result_path, pending)
            result = evaluate(model, loader)
            if result.tokens != targets:
                raise ValueError("held-out target coverage does not match the prepared manifest")
            score = {**pending, "status": "scored", **asdict(result)}
            _write_json(result_path, score)
            scores.append(score)
        evaluation = {
            "protocol": frozen["protocol"], "candidate": frozen["candidate"], "selection": "selection.json",
            "split": "test", "device": "cpu", "precision": "fp32", "scores": scores,
            "mean_cross_entropy": fmean(score["cross_entropy"] for score in scores),
        }
        summary = directory / "summary.json"
        if not summary.exists() or _read_json(summary) != evaluation:
            _write_json(summary, evaluation)
        return evaluation
