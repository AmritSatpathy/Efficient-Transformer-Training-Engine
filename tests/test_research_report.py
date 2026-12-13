"""Check that the portable research report stays tied to its run artifacts."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree

import pytest

from efficient_transformer_training_engine.experiments.selection import (
    TrialResult,
    pareto_frontier,
    score_candidates,
    select_candidate,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "evidence" / "m10"
PROTOCOLS = {
    "Matched tokens": "tokens.json",
    "Matched parameters": "parameters.json",
    "Fixed active time": "wall-time.json",
    "Fixed CUDA memory": "peak-memory.json",
}
SNAPSHOTS = (*PROTOCOLS.values(), "cuda-unavailable.json", "optimizer-screen.json", "optimizer-confirmation.json")


def read_evidence(filename: str) -> dict:
    return json.loads((EVIDENCE / filename).read_text(encoding="utf-8"))


@pytest.mark.parametrize("filename", SNAPSHOTS)
def test_report_evidence_reconciles_with_per_seed_trials(filename: str) -> None:
    report = read_evidence(filename)
    index = read_evidence("sources.json")["reports"][filename]
    assert hashlib.sha256((EVIDENCE / filename).read_bytes()).hexdigest() == index["snapshot_sha256"]
    assert Path(report["study_directory"]).parts[0] == "runs"
    field_names = {field.name for field in fields(TrialResult)}
    trials = [TrialResult(**{key: value for key, value in row.items() if key in field_names})
              for row in report["trials"]]
    assert Counter(trial.status for trial in trials) == report["outcomes"]
    scores = score_candidates(trials, tuple(report["seeds"]))
    assert [asdict(score) for score in scores] == report["candidate_scores"]
    for resource, candidates in report["pareto_frontiers"].items():
        assert pareto_frontier(scores, resource) == candidates
    winner = select_candidate(scores)
    assert (winner.candidate if winner else None) == report["selected_candidate"]

    for key, trial_attribute in (
        ("probe_scored_tokens", "probe_scored_tokens"),
        ("training_scored_tokens", "scored_tokens"),
        ("probe_seconds", "probe_seconds"),
        ("training_wall_seconds", "training_wall_seconds"),
    ):
        assert report["search_cost"]["interrupted_attempts"] == 0
        assert report["search_cost"][key] == pytest.approx(sum(getattr(t, trial_attribute) for t in trials))
        assert report["failed_trials_cost"][key] == pytest.approx(
            sum(getattr(t, trial_attribute) for t in trials if t.status != "ok")
        )

    if report["heldout"]:
        heldout = report["heldout"]
        target_count = read_evidence("tinystories-manifest.json")["splits"]["test"]["tokens"] - 1
        assert winner is not None and heldout["candidate"] == winner.candidate
        assert {row["seed"] for row in heldout["scores"]} == set(report["seeds"])
        assert all(row["tokens"] == target_count and row["perplexity"] == math.exp(row["cross_entropy"])
                   for row in heldout["scores"])
        assert fmean(row["cross_entropy"] for row in heldout["scores"]) == heldout["mean_cross_entropy"]


def test_published_protocol_and_cost_tables_match_the_run_evidence() -> None:
    paper = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    for label, filename in PROTOCOLS.items():
        paper_link = f"[{label}](docs/evidence/m10/{filename})"
        report = read_evidence(filename)
        selected = report["selected_candidate"]
        validation = next(row["validation_cross_entropy"] for row in report["candidate_scores"]
                          if row["candidate"] == selected)
        heldout = report["heldout"]["mean_cross_entropy"]
        accepted, rejected = (report["outcomes"].get(key, 0) for key in ("ok", "rejected"))
        assert f"| {accepted} / {rejected} | `{selected}` | {validation:.6f} | {heldout:.6f} |" in next(
            row for row in paper.splitlines() if row.startswith(f"| {paper_link} |")
        )
        cost = report["search_cost"]
        assert (
            f"| {paper_link} | {cost['probe_scored_tokens']:,} | {cost['probe_seconds']:.3f} | "
            f"{cost['training_scored_tokens']:,} | {cost['training_wall_seconds']:.3f} |"
        ) in paper


def test_published_ablation_tables_match_the_run_evidence() -> None:
    paper = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    cpu = read_evidence("tokens.json")
    for arm in ("mqa", "gqa", "rope", "rmsnorm", "swiglu", "adam", "microbatch_one", "context_64", "depth_one"):
        contrast = next(row for row in cpu["ablations"] if row["candidate"] == arm)
        paired = [row["validation_cross_entropy_delta"] for row in contrast["paired_seeds"]]
        mean = fmean(paired)
        assert mean == contrast["mean_validation_cross_entropy_delta"]
        assert f"| `{arm}` | {paired[0]:+.6f} | {paired[1]:+.6f} | {mean:+.6f} |" in paper

    gpu = read_evidence("peak-memory.json")
    for row in gpu["candidate_scores"]:
        arm = row["candidate"]
        reserved = max(trial["peak_reserved_cuda_bytes"] for trial in gpu["trials"] if trial["candidate"] == arm)
        allocated_mib, reserved_mib = row["peak_allocated_cuda_bytes"] / 2**20, reserved / 2**20
        assert f"| `{arm}` | {row['validation_cross_entropy']:.6f} | {allocated_mib:.2f} | {reserved_mib:.0f} |" in paper


def test_published_figures_resolve_to_their_measured_axes() -> None:
    paper = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    catalog = read_evidence("sources.json")
    for filename, item in catalog["figures"].items():
        path = EVIDENCE / filename
        assert f"(docs/evidence/m10/{filename})" in paper
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        assert ElementTree.parse(path).getroot().tag.endswith("}svg")
        source = read_evidence(item["data"])
        assert source["pareto_frontiers"][item["x_field"]]
        assert all(row[item["x_field"]] is not None and math.isfinite(row[item["y_field"]])
                   for row in source["candidate_scores"])
    for filename, item in catalog["supporting_files"].items():
        assert hashlib.sha256((EVIDENCE / filename).read_bytes()).hexdigest() == item["sha256"]
