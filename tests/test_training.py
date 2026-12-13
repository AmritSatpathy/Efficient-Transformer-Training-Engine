import json
import math
import random
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch
from filelock import FileLock, Timeout

from efficient_transformer_training_engine import main
from efficient_transformer_training_engine.data import (
    IGNORE_INDEX,
    PreparedData,
    TinyStoriesConfig,
    load_prepared_data,
    make_loader,
    pipeline,
    prepare_tinystories,
)
from efficient_transformer_training_engine.data.packing import Sample
from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss
from efficient_transformer_training_engine.training import (
    Evaluation,
    TrainingConfig,
    evaluate,
    load_decoder,
    train,
)
from efficient_transformer_training_engine.training import engine
from efficient_transformer_training_engine.training.checkpoint import (
    capture_rng,
    read_checkpoint,
    restore_rng,
    seed_rng,
    write_checkpoint,
)
from efficient_transformer_training_engine.training.config import learning_rate_at


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PreparedData:
    def stream(_revision: str, split: str) -> Iterator[str]:
        if split == "train":
            yield from (f"Train story {n}. A red rabbit ran home." for n in range(8))
        else:
            yield from (f"Evaluation story {n}. A sleepy lion yawned." for n in range(64))

    monkeypatch.setattr(pipeline, "stream_tinystories", stream)
    config = TinyStoriesConfig(
        train_documents=8, validation_documents=4, test_documents=3, vocab_size=320
    )
    prepared = prepare_tinystories(config, tmp_path / "cache")
    return load_prepared_data(prepared.directory)


@pytest.fixture(autouse=True)
def cpu_threads() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def decoder(data: PreparedData, context: int = 8, dropout: float = 0) -> DecoderConfig:
    return DecoderConfig(data.manifest["vocab_size"], context, 12, 3, 1, 24, dropout)


def records(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def test_warmup_and_cosine_schedule() -> None:
    config = TrainingConfig(max_steps=6, learning_rate=1.0, min_learning_rate=0.2, warmup_steps=2)
    assert [learning_rate_at(config, step) for step in range(1, 8)] == pytest.approx(
        [0.5, 1.0, 0.6 + 0.4 / math.sqrt(2), 0.6, 0.6 - 0.4 / math.sqrt(2), 0.2, 0.2]
    )
    no_warmup = replace(config, warmup_steps=0)
    assert learning_rate_at(no_warmup, 1) == pytest.approx(1.0)
    assert learning_rate_at(no_warmup, 6) == pytest.approx(0.2)
    assert learning_rate_at(replace(no_warmup, max_steps=1), 1) == pytest.approx(1.0)


def test_explicit_schedule_horizon_controls_token_only_runs() -> None:
    config = TrainingConfig(
        max_tokens=1_000, schedule_steps=3, learning_rate=1.0,
        min_learning_rate=0.2, warmup_steps=1,
    )
    assert [learning_rate_at(config, step) for step in range(1, 5)] == pytest.approx(
        [1.0, 0.6, 0.2, 0.2]
    )


@pytest.mark.parametrize("step", [0, -1, True, 1.5])
def test_schedule_rejects_invalid_update_index(step: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        learning_rate_at(TrainingConfig(max_steps=5), step)


@pytest.mark.parametrize(
    "settings, field",
    [
        ({}, "max_steps or max_tokens"),
        ({"max_tokens": 1}, "schedule_steps"),
        ({"max_steps": 1, "warmup_steps": 1}, "warmup_steps"),
        ({"max_steps": 6, "accumulation_steps": 0}, "accumulation_steps"),
        ({"max_steps": 6, "micro_batch_size": -1}, "micro_batch_size"),
        ({"max_steps": 6, "early_stopping_patience": 0}, "early_stopping_patience"),
        ({"max_steps": 6, "max_grad_norm": float("nan")}, "max_grad_norm"),
        ({"max_steps": 6, "min_learning_rate": 1.0}, "learning_rate"),
        ({"max_steps": 6, "data_seed": -1}, "data_seed"),
        ({"max_steps": 6, "optimizer": "reference_adam"}, "optimizer"),
    ],
)
def test_invalid_training_configuration(settings: dict, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        TrainingConfig(**settings)


def test_rng_round_trip_through_checkpoint(tmp_path: Path) -> None:
    device = torch.device("cpu")
    seed_rng(872)
    path = tmp_path / "rng.pt"
    write_checkpoint(path, {"format": 1, "rng": capture_rng(device)})
    expected = (random.random(), np.random.rand(), torch.rand(4).tolist())
    seed_rng(23)
    restore_rng(read_checkpoint(path)["rng"], device)
    assert (random.random(), np.random.rand(), torch.rand(4).tolist()) == expected


def test_checkpoint_publish_survives_interrupted_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.pt"
    write_checkpoint(path, {"format": 1, "value": 3})

    def failed_save(_payload: dict, staging: Path) -> None:
        staging.write_bytes(b"incomplete")
        raise OSError("simulated storage failure")

    monkeypatch.setattr(torch, "save", failed_save)
    with pytest.raises(OSError, match="simulated storage failure"):
        write_checkpoint(path, {"format": 1, "value": 4})
    assert read_checkpoint(path)["value"] == 3
    assert list(tmp_path.iterdir()) == [path]


def test_validation_weights_targets_and_restores_model_mode(data: PreparedData) -> None:
    context = data.manifest["splits"]["validation"]["tokens"] - 2
    model = DecoderLM(decoder(data, context=context, dropout=0.2))
    loader = make_loader(data.dataset("validation", context), batch_size=1)
    first, tail = list(loader)
    model.eval()
    with torch.no_grad():
        nll = sum(next_token_loss(model(x), y, reduction="sum").item() for x, y in (first, tail))
    model.train()
    result = evaluate(model, loader)
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    assert result.tokens == context + 1
    assert result.cross_entropy == pytest.approx(nll / result.tokens)
    assert result.perplexity == pytest.approx(math.exp(nll / result.tokens))


@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_accumulation_matches_combined_batch_with_unequal_valid_counts(
    data: PreparedData, tmp_path: Path, activation_checkpointing: bool,
) -> None:
    context = data.manifest["splits"]["train"]["tokens"] - 2
    model_config = decoder(data, context=context)
    config = TrainingConfig(
        max_steps=1, micro_batch_size=1, accumulation_steps=2, max_grad_norm=100.0,
        learning_rate=0.001, weight_decay=0.0, activation_checkpointing=activation_checkpointing,
    )
    accumulated = train(data, model_config, config, tmp_path / "accumulated")
    combined = train(
        data, model_config, replace(config, micro_batch_size=2, accumulation_steps=1),
        tmp_path / "combined",
    )
    assert accumulated.state.train_tokens == combined.state.train_tokens == context + 1
    for actual, expected in zip(accumulated.model.parameters(), combined.model.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_token_budget_clipping_and_jsonl_metrics(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = torch.nn.utils.clip_grad_norm_
    norms: list[float] = []

    def measure(parameters, *args, **kwargs):
        weights = list(parameters)
        before = original(weights, *args, **kwargs)
        after = torch.linalg.vector_norm(torch.stack(
            [parameter.grad.norm() for parameter in weights if parameter.grad is not None]
        ))
        norms.append(after.item())
        return before

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", measure)
    config = TrainingConfig(
        max_tokens=19, schedule_steps=10, micro_batch_size=2, accumulation_steps=2,
        max_grad_norm=0.001, validate_every=100,
    )
    run = tmp_path / "budget"
    result = train(data, decoder(data, context=4), config, run)
    log = records(run)
    assert result.reason == "max_tokens"
    assert result.state.step == 2
    assert result.state.train_tokens == sum(row["valid_tokens"] for row in log) == 19
    assert log[0]["validation"] is None
    assert log[1]["validation"]["tokens"] == data.manifest["splits"]["validation"]["tokens"] - 1
    assert log[1]["stop_reason"] == "max_tokens"
    assert [row["step"] for row in log] == [1, 2]
    assert all(0 < norm <= 0.001001 for norm in norms)
    for row in log:
        assert row["gradient_norm_before_clip"] > max(norms)
        assert row["tokens_per_second"] == pytest.approx(row["valid_tokens"] / row["update_seconds"])


def test_partial_budget_masks_only_excess_valid_targets() -> None:
    targets = torch.tensor([[IGNORE_INDEX, 1, 2], [3, IGNORE_INDEX, 4]])
    batch = Sample(torch.zeros_like(targets), targets)
    (limited,), count = engine._within_budget((batch, batch), 3)
    assert count == 3
    assert limited.targets.tolist() == [[IGNORE_INDEX, 1, 2], [3, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch.targets[1, -1].item() == 4


@pytest.mark.parametrize(("optimizer", "pause_step"), [("adamw", 2), ("adam", 1), ("sgd", 2)])
def test_resume_matches_batch_order_lr_weights_and_optimizer_with_dropout(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    optimizer: Literal["adamw", "adam", "sgd"], pause_step: int,
) -> None:
    config = TrainingConfig(
        max_steps=5, micro_batch_size=1, accumulation_steps=2, validate_every=2,
        checkpoint_every=3, learning_rate=0.001, min_learning_rate=0.0001,
        warmup_steps=2, schedule_steps=4, optimizer=optimizer,
    )
    context = math.ceil((data.manifest["splits"]["train"]["tokens"] - 1) / 5)
    model = decoder(data, context=context, dropout=0.25)
    original = DecoderLM.forward
    order = []

    def record_inputs(self, inputs):
        if self.training:
            order.append(inputs.flatten().tolist())
        return original(self, inputs)

    monkeypatch.setattr(DecoderLM, "forward", record_inputs)
    full_dir, resumed_dir = tmp_path / "full", tmp_path / "resumed"
    full = train(data, model, config, full_dir)
    expected_batches = order.copy()
    order.clear()
    partial = train(data, model, config, resumed_dir, pause_after_step=pause_step)
    assert partial.reason == "paused"
    assert partial.state.step == pause_step and partial.state.next_batch == 2 * pause_step
    with (resumed_dir / "metrics.jsonl").open("ab") as log:
        log.write(b"uncommitted partial line")
    with pytest.raises(ValueError, match="training config"):
        train(data, model, replace(config, max_steps=6), resumed_dir, resume=True)
    other_optimizer = "adam" if optimizer != "adam" else "adamw"
    with pytest.raises(ValueError, match="training config"):
        train(data, model, replace(config, optimizer=other_optimizer), resumed_dir, resume=True)

    resumed = train(data, model, config, resumed_dir, resume=True)
    assert resumed.reason == full.reason == "max_steps"
    assert resumed.state.epoch == full.state.epoch == 1
    assert order == expected_batches
    logged = records(resumed_dir)
    assert [row["step"] for row in logged] == list(range(1, 6))
    assert [row["learning_rate"] for row in logged] == pytest.approx(
        [0.0005, 0.001, 0.00055, 0.0001, 0.0001]
    )
    for actual, expected in zip(logged, records(full_dir), strict=True):
        assert actual["learning_rate"] == expected["learning_rate"]
        assert actual["train_loss"] == expected["train_loss"]
        assert actual["train_tokens"] == expected["train_tokens"]
        assert actual["validation"] == expected["validation"]
    torch.testing.assert_close(resumed.model.state_dict(), full.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        read_checkpoint(resumed.checkpoint)["optimizer"],
        read_checkpoint(full.checkpoint)["optimizer"], rtol=0, atol=0,
    )
    assert train(data, model, config, resumed_dir, resume=True).reason == "max_steps"
    assert len(records(resumed_dir)) == 5


def test_early_stop_retains_best_and_restores_patience(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measurements = iter([3.0, 2.95, 2.94])
    monkeypatch.setattr(engine, "evaluate", lambda *_: Evaluation(10, next(measurements), None))
    config = TrainingConfig(
        max_steps=10, validate_every=1, early_stopping_patience=2, early_stopping_min_delta=0.1
    )
    model, run = decoder(data), tmp_path / "early"
    paused = train(data, model, config, run, pause_after_step=2)
    assert paused.state.unimproved_validations == 1
    best = paused.best_checkpoint
    assert best is not None
    result = train(data, model, config, run, resume=True)
    assert result.reason == "early_stopping"
    assert result.state.step == 3
    assert result.state.best_step == 1 and result.best_checkpoint == best
    assert not load_decoder(best, data).training
    wrong_data = replace(data, manifest={**data.manifest, "tokenizer_sha256": "different"})
    with pytest.raises(ValueError, match="dataset manifest"):
        load_decoder(best, wrong_data)


def test_resume_rejects_a_concurrent_writer(data: PreparedData, tmp_path: Path) -> None:
    model, config = decoder(data), TrainingConfig(max_steps=2)
    run = tmp_path / "locked"
    train(data, model, config, run, pause_after_step=1)
    with FileLock(run / ".train.lock"):
        with pytest.raises(Timeout):
            train(data, model, config, run, resume=True)
    assert len(records(run)) == 1


def test_resume_rejects_invalid_data_cursor(data: PreparedData, tmp_path: Path) -> None:
    model, config = decoder(data), TrainingConfig(max_steps=2)
    run = tmp_path / "invalid-cursor"
    paused = train(data, model, config, run, pause_after_step=1)
    state = read_checkpoint(paused.checkpoint)
    state["state"]["next_batch"] = -1
    write_checkpoint(paused.checkpoint, state)
    with pytest.raises(ValueError, match="invalid data cursor"):
        train(data, model, config, run, resume=True)
    assert len(records(run)) == 1


@pytest.mark.parametrize("milestone", [3, 4, 5, 6, 7, 8])
def test_legacy_checkpoint_load_and_resume(
    data: PreparedData, tmp_path: Path, milestone: int
) -> None:
    model_config, config = decoder(data), TrainingConfig(max_steps=2)
    if milestone >= 4:
        model_config = replace(
            model_config, d_model=16, num_heads=4, num_kv_heads=2, position_encoding="rope"
        )
    if milestone >= 5:
        model_config = replace(model_config, normalization="rmsnorm", feedforward="swiglu")
    if milestone >= 6:
        config = replace(config, optimizer="adam")
    if milestone >= 7:
        config = replace(config, activation_checkpointing=True)
    if milestone >= 8:
        model_config = replace(model_config, attention_backend="sdpa")
    run = tmp_path / "legacy"
    paused = train(data, model_config, config, run, pause_after_step=1)
    legacy = read_checkpoint(paused.checkpoint)
    for field in ("max_train_seconds", "max_peak_allocated_bytes", "validation_context_length", "shuffle_training"):
        del legacy["training_config"][field]
    for field in ("input_positions", "longest_update_seconds"):
        del legacy["state"][field]
    if milestone < 8:
        del legacy["model_config"]["attention_backend"]
    if milestone < 7:
        for field in ("precision", "activation_checkpointing", "allow_precision_fallback"):
            del legacy["training_config"][field]
        del legacy["effective_precision"]
        del legacy["grad_scaler"]
        del legacy["state"]["skipped_updates"]
    if milestone < 6:
        del legacy["training_config"]["optimizer"]
    if milestone < 5:
        del legacy["model_config"]["normalization"]
        del legacy["model_config"]["feedforward"]
    if milestone == 3:
        del legacy["model_config"]["num_kv_heads"]
        del legacy["model_config"]["position_encoding"]
    write_checkpoint(paused.checkpoint, legacy)
    torch.testing.assert_close(
        load_decoder(paused.checkpoint, data).state_dict(), paused.model.state_dict(), rtol=0, atol=0
    )
    other_norm = "layernorm" if model_config.normalization == "rmsnorm" else "rmsnorm"
    with pytest.raises(ValueError, match="checkpoint's model"):
        train(data, replace(model_config, normalization=other_norm), config, run, resume=True)
    other_optimizer = "sgd" if config.optimizer == "adam" else "adam"
    with pytest.raises(ValueError, match="training config"):
        train(data, model_config, replace(config, optimizer=other_optimizer), run, resume=True)
    resumed = train(data, model_config, config, run, resume=True)
    reference = train(data, model_config, config, tmp_path / "reference")
    assert resumed.state.step == 2
    torch.testing.assert_close(resumed.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kv_heads", "positions", "normalization", "feedforward", "optimizer", "backend"),
    [
        (None, "learned", "layernorm", "gelu", "adamw", "reference"),
        (2, "rope", "layernorm", "gelu", "adam", "reference"),
        (1, "learned", "layernorm", "gelu", "sgd", "reference"),
        (2, "rope", "rmsnorm", "swiglu", "adamw", "sdpa"),
    ],
)
def test_train_and_generate_cli(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    kv_heads: int | None, positions: str, normalization: str, feedforward: str,
    optimizer: str, backend: str,
) -> None:
    config, run = tmp_path / "run.toml", tmp_path / "run"
    attention_settings = (
        "" if kv_heads is None else f'num_kv_heads={kv_heads}\nposition_encoding="{positions}"\n'
    )
    block_settings = (
        "" if normalization == "layernorm" else f'normalization="{normalization}"\n'
    ) + ("" if feedforward == "gelu" else f'feedforward="{feedforward}"\n')
    optimizer_setting = "" if optimizer == "adamw" else f'optimizer="{optimizer}"\n'
    backend_setting = "" if backend == "reference" else f'attention_backend="{backend}"\n'
    config.write_text(
        "[model]\ncontext_length=8\nd_model=16\nnum_heads=4\nnum_layers=1\nffn_dim=24\n"
        f"{attention_settings}{block_settings}{backend_setting}"
        "[training]\nmax_steps=2\nvalidate_every=2\n"
        f"{optimizer_setting}",
        encoding="utf-8",
    )
    train_args = [
        "ette", "train", "--data", str(data.directory), "--config", str(config), "--run-dir", str(run)
    ]
    monkeypatch.setattr(sys, "argv", [*train_args, "--pause-after-step", "1"])
    main()
    assert json.loads(capsys.readouterr().out)["reason"] == "paused"
    monkeypatch.setattr(sys, "argv", [*train_args, "--resume"])
    main()
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["steps"] == 2 and resumed["reason"] == "max_steps"
    assert resumed["effective_precision"] == "fp32" and resumed["skipped_updates"] == 0
    checkpoint = read_checkpoint(Path(resumed["checkpoint"]))
    assert checkpoint["training_config"]["optimizer"] == optimizer
    model_settings = checkpoint["model_config"]
    assert model_settings["num_kv_heads"] == kv_heads
    assert model_settings["position_encoding"] == positions
    assert model_settings["normalization"] == normalization
    assert model_settings["feedforward"] == feedforward
    assert model_settings["attention_backend"] == backend
    monkeypatch.setattr(sys, "argv", [
        "ette", "generate", "--data", str(data.directory), "--checkpoint", resumed["best_checkpoint"],
        "--prompt", "A", "--max-new-tokens", "3",
    ])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["prompt"] == "A" and isinstance(result["completion"], str)
    assert 1 <= len(result["token_ids"]) <= 3


def test_cpu_fallback_is_reported_and_effective_precision_checked_on_resume(
    data: PreparedData, tmp_path: Path
) -> None:
    model = decoder(data, dropout=0.25)
    run = tmp_path / "fallback"
    config = TrainingConfig(max_steps=2, precision="bf16", activation_checkpointing=True)
    with pytest.raises(ValueError, match="requires an available CUDA device"):
        train(data, model, config, run)
    assert not run.exists()

    config = replace(config, allow_precision_fallback=True)
    paused = train(data, model, config, run, pause_after_step=1)
    assert paused.effective_precision == "fp32" and paused.precision_fallback_reason
    metadata = json.loads((run / "run.json").read_text())
    assert metadata["training"]["precision"] == "bf16"
    assert metadata["effective_precision"] == "fp32"
    assert metadata["precision_fallback_reason"] == paused.precision_fallback_reason
    saved = read_checkpoint(paused.checkpoint)
    assert saved["effective_precision"] == "fp32" and saved["grad_scaler"] == {}
    write_checkpoint(paused.checkpoint, {**saved, "effective_precision": "bf16"})
    with pytest.raises(ValueError, match="effective precision"):
        train(data, model, config, run, resume=True)
    write_checkpoint(paused.checkpoint, saved)

    resumed = train(data, model, config, run, resume=True)
    reference = train(data, model, replace(
        config, precision="fp32", allow_precision_fallback=False, activation_checkpointing=False
    ), tmp_path / "reference")
    torch.testing.assert_close(resumed.model.state_dict(), reference.model.state_dict(), atol=0, rtol=0)
    assert all(row["loss_scale"] is None and not row["optimizer_step_skipped"] for row in records(run))


def test_scaler_resume_preserves_backoff_and_accounts_for_skipped_update(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use the real CPU GradScaler on FP32 arithmetic to exercise state and overflow without CUDA.
    scaler_class = torch.amp.GradScaler

    def cpu_scaler(_device: str, *, enabled: bool) -> torch.amp.GradScaler:
        return scaler_class("cpu", init_scale=16.0, growth_interval=2)

    monkeypatch.setattr(engine.torch.amp, "GradScaler", cpu_scaler)
    update = engine._Trainer.update

    def update_with_overflow(trainer, batches, learning_rate):
        if trainer.state.step != 1:
            return update(trainer, batches, learning_rate)
        parameter = trainer.model.token_embeddings.weight
        hook = parameter.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        try:
            return update(trainer, batches, learning_rate)
        finally:
            hook.remove()

    monkeypatch.setattr(engine._Trainer, "update", update_with_overflow)
    config = TrainingConfig(
        max_steps=4, micro_batch_size=1, accumulation_steps=2, activation_checkpointing=True,
    )
    model = decoder(data, dropout=0.25)
    baseline_dir, resumed_dir = tmp_path / "uninterrupted", tmp_path / "resumed"
    baseline = train(data, model, config, baseline_dir)
    paused = train(data, model, config, resumed_dir, pause_after_step=1)
    mid = read_checkpoint(paused.checkpoint)
    assert mid["grad_scaler"]["scale"] == 16
    assert mid["grad_scaler"]["_growth_tracker"] == 1
    resumed = train(data, model, config, resumed_dir, resume=True)

    log = records(resumed_dir)
    assert [row["loss_scale"] for row in log] == [16, 16, 8, 8]
    assert [row["optimizer_step_skipped"] for row in log] == [False, True, False, False]
    assert log[1]["gradient_norm_before_clip"] is None
    assert resumed.state.skipped_updates == baseline.state.skipped_updates == 1
    assert log[-1]["train_tokens"] == sum(row["valid_tokens"] for row in log)
    actual, expected = read_checkpoint(resumed.checkpoint), read_checkpoint(baseline.checkpoint)
    for key in ("model", "optimizer", "grad_scaler"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    assert all(state["step"].item() == 3 for state in actual["optimizer"]["state"].values())
    assert actual["grad_scaler"]["scale"] == 16


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_cuda_amp_accumulation_and_clipping_match_combined_batch(
    data: PreparedData, tmp_path: Path, precision: Literal["fp16", "bf16"]
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable in this PyTorch environment")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("selected CUDA device lacks native BF16")
    context = data.manifest["splits"]["train"]["tokens"] - 2
    model = decoder(data, context=context)
    config = TrainingConfig(
        max_steps=1, micro_batch_size=1, accumulation_steps=2, device="cuda",
        precision=precision, activation_checkpointing=True, optimizer="sgd", max_grad_norm=0.01,
    )
    accumulated = train(data, model, config, tmp_path / "accumulated")
    combined = train(
        data, model, replace(config, micro_batch_size=2, accumulation_steps=1),
        tmp_path / "combined",
    )
    assert accumulated.state.train_tokens == combined.state.train_tokens == context + 1
    assert accumulated.state.skipped_updates == combined.state.skipped_updates == 0
    assert accumulated.effective_precision == combined.effective_precision == precision
    actual = [parameter.grad for parameter in accumulated.model.parameters()]
    expected = [parameter.grad for parameter in combined.model.parameters()]
    assert all(grad is not None and grad.dtype == torch.float32 for grad in actual)
    assert torch.nn.utils.get_total_norm([grad for grad in actual if grad is not None]).item() <= (
        config.max_grad_norm * 1.001
    )
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=0.06)
    state = read_checkpoint(accumulated.checkpoint)["grad_scaler"]
    assert bool(state) == (precision == "fp16")
