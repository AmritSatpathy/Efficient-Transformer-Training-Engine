import json
import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from efficient_transformer_training_engine import main
from efficient_transformer_training_engine.data import PreparedData, TinyStoriesConfig, pipeline, prepare_tinystories
from efficient_transformer_training_engine.experiments import Budget, Candidate, StudyConfig, run_study
from efficient_transformer_training_engine.experiments import heldout
from efficient_transformer_training_engine.experiments.cli import load_study_settings
from efficient_transformer_training_engine.experiments.reporting import TrialMetrics, _figures, _metrics, write_report
from efficient_transformer_training_engine.experiments.results import load_study
from efficient_transformer_training_engine.experiments.selection import score_candidates
from efficient_transformer_training_engine.model import DecoderConfig
from efficient_transformer_training_engine.training import TrainingConfig


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PreparedData:
    def stream(_revision: str, split: str) -> Iterator[str]:
        for index in range(32):
            yield f"{split} story {index}. Small cats investigated their garden."

    monkeypatch.setattr(pipeline, "stream_tinystories", stream)
    return prepare_tinystories(TinyStoriesConfig(train_documents=6, validation_documents=3, test_documents=3,
                                               vocab_size=320), tmp_path / "data")


def run_fixture(data: PreparedData, root: Path, final: bool = True) -> None:
    cfg = TrainingConfig(max_steps=3, micro_batch_size=2, validate_every=1)
    model = DecoderConfig(data.manifest["vocab_size"], 8, 8, 2, 2, 16)
    arms = (
        Candidate("conventional", model, cfg),
        Candidate("shorter", replace(model, context_length=4), replace(cfg, accumulation_steps=2)),
        Candidate("unsupported", model, replace(cfg, precision="bf16")),
    )
    run_study(data, arms, Budget("tokens", train_tokens=17), StudyConfig(4, (7, 13), final_evaluation=final), root)


def test_final_evaluation_scores_only_winner_and_caches_each_seed(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "study"
    splits = []
    original = PreparedData.dataset

    def record_split(self, split, context):
        splits.append((split, context))
        return original(self, split, context)

    monkeypatch.setattr(PreparedData, "dataset", record_split)
    run_fixture(data, root)
    assert set(splits) == {("train", 8), ("train", 4), ("validation", 4)}
    study = load_study(root)
    result = heldout.run_heldout(data, root)
    assert result["candidate"] == study.selected and result["split"] == "test"
    assert [score["seed"] for score in result["scores"]] == [7, 13]
    expected_targets = data.manifest["splits"]["test"]["tokens"] - 1
    assert all(score["tokens"] == expected_targets for score in result["scores"])
    assert all(score["perplexity"] == math.exp(score["cross_entropy"]) for score in result["scores"])
    assert splits.count(("test", 4)) == 2
    assert heldout.run_heldout(data, root) == result
    assert splits.count(("test", 4)) == 2
    frozen = json.loads((root / "heldout" / "selection.json").read_text())
    assert {row["seed"] for row in frozen["checkpoints"]} == {7, 13}
    assert all(f"trials/{study.selected}/" in row["path"] for row in frozen["checkpoints"])
    path = root / frozen["checkpoints"][0]["path"]
    with path.open("ab") as file:
        file.write(b"modified")
    with pytest.raises(ValueError, match="frozen held-out selection"):
        heldout.run_heldout(data, root)
    assert splits.count(("test", 4)) == 2


def test_heldout_requires_predeclaration_and_unchanged_token_stream(
    data: PreparedData, tmp_path: Path,
) -> None:
    screening = tmp_path / "screening"
    run_fixture(data, screening, final=False)
    assert "final_evaluation" not in load_study(screening).plan["study"]
    with pytest.raises(ValueError, match="before the study starts"):
        heldout.run_heldout(data, screening)
    assert not (screening / "heldout").exists()
    final = tmp_path / "final"
    run_fixture(data, final)
    path = data.directory / "test.bin"
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="stream checksum"):
        heldout.run_heldout(data, final)


def test_interrupted_heldout_is_never_replayed(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "study"
    run_fixture(data, root)
    calls = 0

    def partial(*args):
        nonlocal calls
        calls += 1
        raise InterruptedError("failed after held-out scoring began")

    monkeypatch.setattr(heldout, "evaluate", partial)
    with pytest.raises(InterruptedError):
        heldout.run_heldout(data, root)
    with pytest.raises(ValueError, match="cannot be retried"):
        heldout.run_heldout(data, root)
    assert calls == 1


def test_no_feasible_winner_is_not_scored(data: PreparedData, tmp_path: Path) -> None:
    root = tmp_path / "rejected"
    model = DecoderConfig(data.manifest["vocab_size"], 8, 8, 2, 1, 16)
    run_study(data, (Candidate("cpu_only", model, TrainingConfig(max_steps=2)),),
              Budget("peak_memory", 17, peak_allocated_cuda_bytes=512), StudyConfig(4, final_evaluation=True), root)
    with pytest.raises(ValueError, match="no feasible"):
        heldout.run_heldout(data, root)
    assert not (root / "heldout").exists()


def test_report_exports_real_curves_and_paired_differences(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("matplotlib")
    root = tmp_path / "study"
    output = tmp_path / "report"
    run_fixture(data, root)
    monkeypatch.setattr(sys, "argv", ["ette", "report", "--study", str(root), "--output", str(output)])
    main()
    cli = json.loads(capsys.readouterr().out)
    report = json.loads((output / "report.json").read_text())
    assert set(cli["figures"]) == {
        "loss.svg", "perplexity-tokens.svg", "perplexity-time.svg", "throughput-context.svg", "pareto-compute.svg",
    }
    assert all("<svg" in (output / name).read_text() for name in cli["figures"])
    assert set(report["unavailable_figures"]) == {"memory-model-size.svg", "pareto-memory.svg"}
    assert report["outcomes"] == {"ok": 4, "rejected": 2}
    assert report["throughput_context_candidates"] == ["conventional", "shorter"]
    assert report["search_cost"]["training_scored_tokens"] == 68
    assert report["failed_trials_cost"]["training_scored_tokens"] == 0
    trials = report["trials"]
    assert trials[0]["validation_perplexity"] == math.exp(trials[0]["validation_cross_entropy"])
    assert trials[0]["training_tokens_per_second"] == trials[0]["scored_tokens"] / trials[0]["training_seconds"]
    assert trials[0]["max_pre_clip_gradient_norm"] > 0
    assert (root / trials[0]["metrics_path"]).is_file()
    changes = {row["candidate"]: row for row in report["ablations"]}
    assert changes["shorter"]["settings_changed"]["model"] == {"context_length": [8, 4]}
    assert [row["seed"] for row in changes["shorter"]["paired_seeds"]] == [7, 13]
    assert changes["unsupported"]["paired_seeds"] == []
    assert (output / "trials.csv").is_file() and (output / "ablations.csv").is_file()
    assert not (root / "heldout").exists()
    with pytest.raises(FileExistsError):
        write_report(root, output)


def test_report_plots_memory_for_measured_trial_records(data: PreparedData, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    root = tmp_path / "study"
    out = tmp_path / "figures"
    out.mkdir()
    run_fixture(data, root)
    study = load_study(root)
    measured = []
    trials = []
    for item in study.trials:
        metrics = _metrics(study.root, item)
        if item.result.status == "ok":
            allocated = item.result.parameters * 100 + item.result.seed
            reserved = allocated * 2
            trials.append(replace(item.result, peak_allocated_cuda_bytes=allocated, peak_reserved_cuda_bytes=reserved))
            measured.append(TrialMetrics({**metrics.record, "peak_allocated_cuda_bytes": allocated,
                                          "peak_reserved_cuda_bytes": reserved}, metrics.updates))
    figures, missing = _figures(out, study, measured, score_candidates(trials, study.config.seeds), "conventional")
    assert {"memory-model-size.svg", "pareto-memory.svg"}.issubset(figures)
    assert not missing
    assert "Peak CUDA memory by model size" in (out / "memory-model-size.svg").read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch environment")
def test_cuda_peak_memory_study_reports_and_finalizes(data: PreparedData, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    model = DecoderConfig(data.manifest["vocab_size"], 8, 8, 2, 1, 16)
    training = TrainingConfig(max_steps=3, micro_batch_size=2, validate_every=1, device="cuda")
    arms = (
        Candidate("conventional", model, training),
        Candidate("fp16", model, replace(training, precision="fp16")),
    )
    cap = 32 * 1024 * 1024
    root = tmp_path / "study"
    study = run_study(
        data, arms, Budget("peak_memory", train_tokens=17, peak_allocated_cuda_bytes=cap),
        StudyConfig(4, (7, 13), final_evaluation=True), root,
    )
    assert study.selected_candidate in {"conventional", "fp16"}
    assert [trial.effective_precision for trial in study.trials] == ["fp32", "fp32", "fp16", "fp16"]
    assert all(trial.status == "ok" and trial.scored_tokens == 17 for trial in study.trials)
    for trial in study.trials:
        allocated, reserved = trial.peak_allocated_cuda_bytes, trial.peak_reserved_cuda_bytes
        assert allocated is not None and reserved is not None
        assert 0 < allocated <= cap and allocated <= reserved

    final = heldout.run_heldout(data, root)
    assert final["candidate"] == study.selected_candidate and final["device"] == "cpu"
    targets = data.manifest["splits"]["test"]["tokens"] - 1
    assert [(score["seed"], score["tokens"]) for score in final["scores"]] == [(7, targets), (13, targets)]
    report = write_report(root, tmp_path / "report")
    assert {"memory-model-size.svg", "pareto-memory.svg"}.issubset(report["figures"])
    assert report["pareto_frontiers"]["peak_allocated_cuda_bytes"] == study.memory_frontier
    assert report["heldout"] == final


def test_reader_rejects_summary_inconsistent_with_trials(data: PreparedData, tmp_path: Path) -> None:
    root = tmp_path / "study"
    run_fixture(data, root)
    summary = root / "summary.json"
    contents = json.loads(summary.read_text())
    contents["trials"][0]["validation_cross_entropy"] = -1
    summary.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="committed trial"):
        load_study(root)


def test_budget_override_and_finalize_cli(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "matrix.toml"
    config.write_text(
        '[study]\nvalidation_context_length=4\nfinal_evaluation=true\n[budget]\nprotocol="tokens"\ntrain_tokens=1\n'
        '[model]\ncontext_length=8\nd_model=8\nnum_heads=2\nnum_layers=1\nffn_dim=16\n'
        '[training]\nmax_steps=2\n[[candidates]]\nname="conventional"\n'
    )
    budget_path = tmp_path / "budget.toml"
    budget_path.write_text('[budget]\nprotocol="parameters"\ntrain_tokens=17\ntarget_parameters=3200\n')
    arms, budget, study = load_study_settings(data, config, budget_path=budget_path)
    assert arms[0].name == "conventional" and study.final_evaluation
    assert budget.protocol == "parameters" and budget.train_tokens == 17
    root = tmp_path / "final"
    run_study(data, arms, Budget("tokens", train_tokens=17), study, root)
    monkeypatch.setattr(sys, "argv", ["ette", "finalize", "--study", str(root), "--data", str(data.directory)])
    main()
    first = capsys.readouterr().out
    assert json.loads(first)["candidate"] == "conventional"
    receipts = {path: path.stat().st_mtime_ns for path in (root / "heldout").glob("*.json")}
    main()
    assert capsys.readouterr().out == first
    assert {path: path.stat().st_mtime_ns for path in receipts} == receipts
