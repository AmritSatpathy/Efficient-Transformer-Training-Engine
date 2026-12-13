"""Load a TOML candidate matrix and run a budgeted study from the CLI."""

import argparse
import json
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

from filelock import Timeout

from ..data import PreparedData, load_prepared_data
from ..model import DecoderConfig
from ..training import TrainingConfig
from .config import Budget, Candidate, StudyConfig
from .planner import run_study


def load_study_settings(
    data: PreparedData, path: Path, *, budget_path: Path | None = None,
) -> tuple[tuple[Candidate, ...], Budget, StudyConfig]:
    with path.open("rb") as file:
        settings = tomllib.load(file)
    if settings.keys() != {"study", "budget", "model", "training", "candidates"}:
        raise ValueError("config requires [study], [budget], [model], [training] and [[candidates]]")
    study_settings = settings["study"]
    if "seeds" in study_settings:
        study_settings["seeds"] = tuple(study_settings["seeds"])
    study = StudyConfig(**study_settings)
    budget_settings = settings["budget"]
    if budget_path is not None:
        with budget_path.open("rb") as file:
            overlay = tomllib.load(file)
        if overlay.keys() != {"budget"}:
            raise ValueError("the budget override requires exactly one [budget] table")
        budget_settings = overlay["budget"]
    budget = Budget(**budget_settings)
    model = DecoderConfig(**{"vocab_size": data.manifest["vocab_size"], **settings["model"]})
    training = TrainingConfig(**settings["training"])
    candidates = []
    for arm in settings["candidates"]:
        if not isinstance(arm, dict) or "name" not in arm or arm.keys() - {"name", "model", "training"}:
            raise ValueError("each [[candidates]] entry requires name and accepts model and training overrides")
        candidates.append(Candidate(
            arm["name"], replace(model, **arm.get("model", {})), replace(training, **arm.get("training", {})),
        ))
    return tuple(candidates), budget, study


def study_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        data = load_prepared_data(Path(args.data))
        budget_path = Path(args.budget) if args.budget is not None else None
        candidates, budget, study = load_study_settings(data, Path(args.config), budget_path=budget_path)
        result = run_study(data, candidates, budget, study, Path(args.run_dir))
    except (OSError, TypeError, ValueError, Timeout) as error:
        parser.error(str(error))
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


def report_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .reporting import write_report

    try:
        report = write_report(Path(args.study), Path(args.output), reference=args.reference)
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"directory": args.output, "figures": report["figures"]}, indent=2))


def finalize_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .heldout import run_heldout

    try:
        data = load_prepared_data(Path(args.data))
        result = run_heldout(data, Path(args.study))
    except (OSError, TypeError, ValueError, KeyError, Timeout) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
