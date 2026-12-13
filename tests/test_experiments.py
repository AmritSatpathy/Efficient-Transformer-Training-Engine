import json
import sys
from collections.abc import Iterator
from dataclasses import replace
from itertools import batched, product
from pathlib import Path

import pytest
import torch
from filelock import FileLock, Timeout

from efficient_transformer_training_engine import main
from efficient_transformer_training_engine.data import (
    IGNORE_INDEX, PreparedData, TinyStoriesConfig, pipeline, prepare_tinystories,
)
from efficient_transformer_training_engine.experiments import Budget, Candidate, StudyConfig, planner, run_study
from efficient_transformer_training_engine.experiments.config import decoder_parameter_count
from efficient_transformer_training_engine.experiments.selection import (
    TrialResult, pareto_frontier, score_candidates, select_candidate,
)
from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM
from efficient_transformer_training_engine.profiling import ProfileConfig, ProfileResult, profile_training
from efficient_transformer_training_engine.training import TrainingConfig, engine, train


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PreparedData:
    def stream(_revision: str, split: str) -> Iterator[str]:
        for index in range(36):
            yield f"{split} story {index}. A quiet and curious cat walked home."

    monkeypatch.setattr(pipeline, "stream_tinystories", stream)
    return prepare_tinystories(
        TinyStoriesConfig(train_documents=6, validation_documents=2, test_documents=2, vocab_size=320),
        tmp_path / "cache",
    )


def model_for(data: PreparedData) -> DecoderConfig:
    return DecoderConfig(data.manifest["vocab_size"], 8, 8, 2, 1, 16, dropout=0.15)


def base_training() -> TrainingConfig:
    return TrainingConfig(max_steps=4, validate_every=100, early_stopping_patience=1)


@pytest.mark.parametrize("options", [
    {"protocol": "tokens", "train_tokens": 10, "target_parameters": 400},
    {"protocol": "parameters", "target_parameters": 400},
    {"protocol": "parameters", "train_tokens": 10, "target_parameters": 400, "parameter_tolerance": 1.0},
    {"protocol": "wall_time", "train_seconds": 1, "train_tokens": 10},
    {"protocol": "wall_time", "train_seconds": float("nan")},
    {"protocol": "peak_memory", "peak_allocated_cuda_bytes": 500},
    {"protocol": "peak_memory", "train_tokens": 10, "peak_allocated_cuda_bytes": True},
    {"protocol": "tokens", "train_tokens": 10, "parameter_tolerance": 0.05},
])
def test_protocols_require_independent_limits(options: dict) -> None:
    with pytest.raises(ValueError):
        Budget(**options)


def test_budget_drives_training_and_checks_parameters() -> None:
    params = Budget("parameters", train_tokens=10, target_parameters=400)
    assert params.matches_parameters(380) and params.matches_parameters(420)
    assert not params.matches_parameters(379) and not params.matches_parameters(421)
    budgets = [
        Budget("tokens", train_tokens=10), params, Budget("wall_time", train_seconds=1),
        Budget("peak_memory", train_tokens=10, peak_allocated_cuda_bytes=500),
    ]
    for budget in budgets:
        trained = budget.training_for(base_training(), 19, 4)
        assert (trained.max_tokens, trained.max_train_seconds, trained.max_peak_allocated_bytes) == (
            budget.train_tokens, budget.train_seconds, budget.peak_allocated_cuda_bytes,
        )
        assert trained.max_steps is None and trained.early_stopping_patience is None
        assert (trained.schedule_horizon, trained.seed, trained.validation_context_length) == (4, 19, 4)
        assert trained.shuffle_training is False


def test_analytical_count_matches_allocated_parameters() -> None:
    for tied, kv_heads, positions, norm, ffn, backend in product(
        (True, False), (None, 1, 2), ("learned", "rope"), ("layernorm", "rmsnorm"),
        ("gelu", "swiglu"), ("reference", "sdpa"),
    ):
        config = DecoderConfig(
            19, 5, 16, 4, 2, 11, tie_embeddings=tied, num_kv_heads=kv_heads,
            position_encoding=positions, normalization=norm, feedforward=ffn, attention_backend=backend,
        )
        assert decoder_parameter_count(config) == DecoderLM(config).parameter_count()


def test_feasibility_budget_and_pareto_ordering() -> None:
    def trial(name: str, seed: int, loss: float, flops: int, seconds: float, peak: int | None) -> TrialResult:
        return TrialResult(
            name, seed, "ok", "complete", 100, validation_cross_entropy=loss, validation_tokens=10,
            estimated_matmul_flops=flops, training_seconds=seconds, peak_allocated_cuda_bytes=peak,
        )

    results = [
        trial("accurate-z", 2, 1.2, 20, 3, 70), trial("accurate-z", 1, 0.8, 20, 3, 80),
        trial("accurate-a", 1, 0.8, 20, 3, 80), trial("accurate-a", 2, 1.2, 20, 3, 70),
        trial("efficient", 1, 1.4, 10, 2, 30), trial("efficient", 2, 1.6, 10, 2, 40),
        trial("dominated", 1, 1.5, 30, 4, 50), trial("dominated", 2, 1.5, 30, 4, 50),
        trial("unmeasured", 1, 1.5, 10, 1, None), trial("unmeasured", 2, 1.5, 10, 1, None),
        trial("missing", 1, 0.0, 1, 1, 1),
        trial("oom", 1, 0.0, 1, 1, 1), replace(trial("oom", 2, 0.0, 1, 1, 1), status="oom"),
        trial("rejected", 1, 0.0, 1, 1, 1), replace(trial("rejected", 2, 0.0, 1, 1, 1), status="rejected"),
        trial("nonfinite", 1, float("inf"), 1, 1, 1), trial("nonfinite", 2, 0.0, 1, 1, 1),
    ]
    scores = score_candidates(results, (1, 2))
    assert scores == score_candidates(reversed(results), (1, 2))
    assert [score.candidate for score in scores] == ["accurate-a", "accurate-z", "dominated", "efficient", "unmeasured"]
    selected = select_candidate(reversed(scores))
    assert selected is not None and selected.candidate == "accurate-a"
    assert selected.peak_allocated_cuda_bytes == 80
    assert pareto_frontier(scores, "estimated_matmul_flops") == ["accurate-a", "accurate-z", "efficient", "unmeasured"]
    assert pareto_frontier(scores, "training_seconds") == ["accurate-a", "accurate-z", "unmeasured"]
    assert pareto_frontier(scores, "peak_allocated_cuda_bytes") == ["accurate-a", "accurate-z", "efficient"]
    assert select_candidate([]) is None


def test_training_and_probe_reject_overruns_or_missing_measurements(data: PreparedData) -> None:
    budget = Budget("peak_memory", train_tokens=17, peak_allocated_cuda_bytes=500)
    run = TrialResult("model", 1, "ok", "complete", 10, training_seconds=0.5, scored_tokens=17,
                      validation_cross_entropy=1.0, validation_tokens=11, peak_allocated_cuda_bytes=500)
    assert planner._training_limit(run, budget, 11) is None
    assert "exceeds" in planner._training_limit(replace(run, peak_allocated_cuda_bytes=501), budget, 11)
    assert "requires" in planner._training_limit(replace(run, peak_allocated_cuda_bytes=None), budget, 11)
    assert "exact" in planner._training_limit(replace(run, scored_tokens=16), budget, 11)
    assert "common" in planner._training_limit(run, budget, 10)
    assert "overran" in planner._training_limit(run, Budget("wall_time", train_seconds=0.4), 11)

    probe = ProfileResult("ok", model_for(data), base_training(), ProfileConfig(1, 1), {}, data.manifest, "fp32", None)
    study = StudyConfig(4, cuda_headroom_bytes=100)
    assert "requires" in planner._probe_limit(probe, budget, study, 1_000)
    probe = replace(probe, probe_peak_allocated_cuda_bytes=500, probe_peak_reserved_cuda_bytes=700)
    assert planner._probe_limit(probe, budget, study, 800) is None
    assert "headroom" in planner._probe_limit(probe, budget, study, 799)
    assert "exceeds" in planner._probe_limit(replace(probe, probe_peak_allocated_cuda_bytes=501), budget, study, 1_000)
    timed_probe = profile_training(data, model_for(data), base_training(), ProfileConfig(1, 1), collect_attention_trace=False)
    assert timed_probe.measurements is not None
    assert timed_probe.attention is None and timed_probe.completed_probe_updates == 2
    assert "mean probe update" in planner._probe_limit(
        timed_probe, Budget("wall_time", train_seconds=timed_probe.measurements.elapsed_seconds / 2), study, None,
    )


def test_training_budgets_share_target_order_and_wall_stops_at_update_boundary(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = Budget("tokens", train_tokens=29)
    target_streams = []
    for context, batch_size, accum in [(8, 2, 1), (5, 1, 3)]:
        cfg = budget.training_for(replace(base_training(), micro_batch_size=batch_size, accumulation_steps=accum), 1, 4)
        remaining = budget.train_tokens
        targets: list[int] = []
        for epoch in range(2):
            dataset = data.dataset("train", context)
            loader = engine._epoch_batches(dataset, cfg, engine.TrainingState(epoch=epoch))
            for group in batched(loader, accum):
                subset, count = engine._within_budget(group, remaining)
                remaining -= count
                targets.extend(token for sample in subset for token in sample.targets.flatten().tolist()
                               if token != IGNORE_INDEX)
                if not remaining:
                    break
            if not remaining:
                break
        target_streams.append(targets)
    assert len(target_streams[0]) == 29 and target_streams[0] == target_streams[1]

    seconds = iter((0.0, 0.25, 0.25, 0.5))
    monkeypatch.setattr(engine, "perf_counter", lambda: next(seconds))
    cfg = Budget("wall_time", train_seconds=0.7).training_for(base_training(), 1, 4)
    result = train(data, model_for(data), cfg, tmp_path / "timed")
    assert result.state.step == 2 and result.state.train_seconds == 0.5
    assert result.reason == "max_train_seconds"
    last = json.loads((tmp_path / "timed" / "metrics.jsonl").read_text().splitlines()[-1])
    assert last["validation"]["tokens"] == data.manifest["splits"]["validation"]["tokens"] - 1


def test_matrix_persists_terminal_results_and_retries_interrupted_seed(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = base_training()
    model = model_for(data)
    arms = (
        Candidate("probe_oom", replace(model, d_model=12), cfg),
        Candidate("training_oom", replace(model, d_model=16), cfg),
        Candidate("rejected", replace(model, context_length=3), cfg),
        Candidate("survivor", model, cfg),
    )
    budget = Budget("tokens", train_tokens=17)
    study = StudyConfig(4, seeds=(7, 19))
    root = tmp_path / "matrix"
    probes = []
    calls = []
    splits = []
    original_dataset = PreparedData.dataset

    def dataset(self, split, context):
        splits.append((split, context))
        return original_dataset(self, split, context)

    def probe(prepared, model_config, config, profile, **options):
        probes.append((model_config.d_model, config.seed))
        if model_config.d_model == 12:
            raise torch.OutOfMemoryError("simulated probe OOM")
        return profile_training(prepared, model_config, config, profile, **options)

    def train_once(prepared, model_config, config, directory):
        calls.append((model_config.d_model, config.seed))
        if model_config.d_model == 16:
            raise torch.OutOfMemoryError("simulated training OOM")
        result = train(prepared, model_config, config, directory)
        if config.seed == 19 and calls.count((8, 19)) == 1:
            raise InterruptedError("simulated interruption after training")
        return result

    monkeypatch.setattr(PreparedData, "dataset", dataset)
    monkeypatch.setattr(planner, "profile_training", probe)
    monkeypatch.setattr(planner, "train", train_once)
    with pytest.raises(InterruptedError, match="simulated interruption"):
        run_study(data, arms, budget, study, root)
    interrupted = root / "trials" / "survivor" / "19" / "attempt-0001"
    assert (interrupted / "probe.json").exists() and not (interrupted / "result.json").exists()
    with (interrupted / "training" / "metrics.jsonl").open("a") as log:
        log.write('{"train_tokens":')

    result = run_study(data, arms, budget, study, root)
    assert [(row.candidate, row.seed, row.status, row.stage) for row in result.trials] == [
        ("probe_oom", 7, "oom", "probe"), ("probe_oom", 19, "oom", "probe"),
        ("training_oom", 7, "oom", "training"), ("training_oom", 19, "oom", "training"),
        ("rejected", 7, "rejected", "setup"), ("rejected", 19, "rejected", "setup"),
        ("survivor", 7, "ok", "complete"), ("survivor", 19, "ok", "complete"),
    ]
    assert len(list(root.glob("trials/*/*/attempt-*/result.json"))) == 8
    assert (interrupted.parent / "attempt-0002" / "result.json").is_file()
    assert result.selected_candidate == "survivor" and result.memory_frontier == []
    assert result.compute_frontier == result.time_frontier == ["survivor"]
    assert result.search_cost.interrupted_attempts == 1
    assert result.search_cost.training_scored_tokens == 3 * 17
    assert result.search_cost.probe_scored_tokens > sum(row.probe_scored_tokens for row in result.trials)
    assert result.search_cost.interrupted_logged_training_seconds > 0
    assert set(splits) == {("train", 8), ("validation", 4)}
    finished = result.trials[-1]
    assert finished.validation_tokens == data.manifest["splits"]["validation"]["tokens"] - 1
    assert finished.checkpoint is not None
    old = torch.load(interrupted / "training" / "last.pt", weights_only=False)
    retry = torch.load(root / finished.checkpoint, weights_only=False)
    assert all(torch.equal(value, retry["model"][name]) for name, value in old["model"].items())
    assert calls.count((8, 19)) == 2 and probes.count((8, 19)) == 2
    previous_calls, previous_probes = calls.copy(), probes.copy()
    assert run_study(data, arms, budget, study, root) == result
    assert calls == previous_calls and probes == previous_probes
    with pytest.raises(ValueError, match="different plan"):
        run_study(data, arms, replace(budget, train_tokens=18), study, root)
    with FileLock(root / ".study.lock"), pytest.raises(Timeout):
        run_study(data, arms, budget, study, root)


def test_parameter_and_memory_protocols_apply_to_real_cpu_matrix(data: PreparedData, tmp_path: Path) -> None:
    model, training = model_for(data), base_training()
    arms = (Candidate("match", model, training), Candidate("different", replace(model, d_model=16), training))
    study = StudyConfig(4)
    result = run_study(
        data, arms, Budget("parameters", train_tokens=17, target_parameters=decoder_parameter_count(model)),
        study, tmp_path / "parameters",
    )
    assert result.selected_candidate == "match"
    matching, outside = result.trials
    assert matching.scored_tokens == 17 and matching.estimated_matmul_flops > 0
    assert outside.status == "rejected" and outside.stage == "setup" and outside.probe_seconds == 0
    result = run_study(
        data, arms, Budget("peak_memory", train_tokens=17, peak_allocated_cuda_bytes=1_000_000),
        study, tmp_path / "memory",
    )
    assert result.memory_frontier == [] and result.selected_candidate is None
    assert all(row.status == "rejected" and row.reason == "peak-memory protocol requires measurable CUDA memory"
               for row in result.trials)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch environment")
def test_cuda_matrix_applies_measured_peak(data: PreparedData, tmp_path: Path) -> None:
    arms = (Candidate("decoder", model_for(data), replace(base_training(), device="cuda")),)
    study = StudyConfig(4)
    result = run_study(
        data, arms, Budget("peak_memory", train_tokens=17, peak_allocated_cuda_bytes=32 * 1024 * 1024),
        study, tmp_path / "fits",
    )
    assert result.memory_frontier == ["decoder"]
    trial = result.trials[0]
    assert trial.peak_allocated_cuda_bytes is not None
    assert 0 < trial.peak_allocated_cuda_bytes <= 32 * 1024 * 1024
    limited = run_study(
        data, arms, Budget("peak_memory", train_tokens=17, peak_allocated_cuda_bytes=1),
        study, tmp_path / "too_small",
    )
    failed = limited.trials[0]
    assert failed.status == "rejected" and failed.stage == "probe"
    assert "exceeds CUDA cap" in failed.reason


def test_cli_emits_summary_with_overrides(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "study.toml"
    config.write_text(
        '[study]\nvalidation_context_length=4\nseeds=[13]\n[budget]\nprotocol="tokens"\ntrain_tokens=17\n'
        '[model]\ncontext_length=8\nd_model=8\nnum_heads=2\nnum_layers=1\nffn_dim=16\n'
        '[training]\nmax_steps=2\n[[candidates]]\nname="base"\n'
        '[[candidates]]\nname="small"\nmodel={ context_length=5 }\ntraining={ micro_batch_size=1 }\n'
    )
    root = tmp_path / "study"
    monkeypatch.setattr(sys, "argv", [
        "ette", "study", "--data", str(data.directory), "--config", str(config), "--run-dir", str(root),
    ])
    main()
    report = json.loads(capsys.readouterr().out)
    assert json.loads((root / "summary.json").read_text()) == report
    assert report["protocol"] == "tokens"
    assert report["selected_candidate"] in ("base", "small")
    assert [(row["seed"], row["scored_tokens"]) for row in report["trials"]] == [(13, 17), (13, 17)]
    assert report["trials"][0]["validation_tokens"] == report["trials"][1]["validation_tokens"]
    plan = json.loads((root / "plan.json").read_text())
    assert plan["dataset_manifest"] == data.manifest
    assert plan["candidates"][1]["model"]["context_length"] == 5
    assert plan["candidates"][1]["training"]["micro_batch_size"] == 1
