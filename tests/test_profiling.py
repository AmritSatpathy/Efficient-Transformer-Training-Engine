import json
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn.attention import sdpa_kernel

from efficient_transformer_training_engine import main
from efficient_transformer_training_engine.data import (
    IGNORE_INDEX, PreparedData, TinyStoriesConfig, pipeline, prepare_tinystories,
)
from efficient_transformer_training_engine.data.packing import Sample
from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM
from efficient_transformer_training_engine.model.attention import SDPA_FALLBACK_EVENT
from efficient_transformer_training_engine.profiling import ProfileConfig, profile_training
from efficient_transformer_training_engine.profiling import benchmark
from efficient_transformer_training_engine.profiling.metrics import (
    attention_evidence, estimated_training_flops, tensor_bytes,
)
from efficient_transformer_training_engine.training import TrainingConfig


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PreparedData:
    def stream(_revision: str, split: str) -> Iterator[str]:
        for index in range(48):
            yield f"{split} story {index}. A small cat walked home."

    monkeypatch.setattr(pipeline, "stream_tinystories", stream)
    config = TinyStoriesConfig(train_documents=6, validation_documents=3, test_documents=3, vocab_size=320)
    return prepare_tinystories(config, tmp_path / "cache")


def model_for(data: PreparedData) -> DecoderConfig:
    return DecoderConfig(
        data.manifest["vocab_size"], 8, 16, 4, 1, 24, num_kv_heads=2,
        attention_backend="sdpa", position_encoding="rope",
    )


@pytest.mark.parametrize(("warmup", "measured"), [(0, 1), (1, 0), (True, 2)])
def test_invalid_profile_budgets(warmup: int, measured: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ProfileConfig(warmup_steps=warmup, measured_steps=measured)


def test_flops_and_tensor_byte_accounting() -> None:
    config = DecoderConfig(17, 4, 8, 2, 2, 12, num_kv_heads=1, feedforward="swiglu")
    assert estimated_training_flops(config, 2, 4, activation_checkpointing=False) == 58_752
    assert estimated_training_flops(config, 2, 4, activation_checkpointing=True) == 76_160
    assert tensor_bytes({"a": torch.ones(3, dtype=torch.float64), "b": [torch.ones(4, dtype=torch.float16), 5]}) == 32


def test_dispatch_evidence_preserves_unknown_operators_without_guessing() -> None:
    observed = ["aten::scaled_dot_product_attention", "aten::_scaled_dot_product_unrecognized"]
    backends, raw = attention_evidence(observed)
    assert backends == [] and set(raw) == set(observed)
    actual, _ = attention_evidence([
        *observed, "aten::_scaled_dot_product_flash_attention_for_cpu", SDPA_FALLBACK_EVENT
    ])
    assert actual == ["flash_cpu", "reference_fallback"]


def test_warmed_cpu_profile_records_measurements_and_separate_trace(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = model_for(data)
    training = TrainingConfig(max_steps=1, max_tokens=1, micro_batch_size=2, accumulation_steps=2)
    trace = tmp_path / "trace.json"
    calls: list[tuple[Sample, ...]] = []
    update = benchmark._Trainer.update

    def record_batches(self, group, rate, **kwargs):
        calls.append(group)
        return update(self, group, rate, **kwargs)

    monkeypatch.setattr(benchmark._Trainer, "update", record_batches)
    result = profile_training(data, model, training, ProfileConfig(1, 2), trace_path=trace)
    assert result.status == "ok" and result.oom is None
    assert result.dataset_manifest["tokenizer_sha256"] == data.manifest["tokenizer_sha256"]
    measurements, attention = result.measurements, result.attention
    assert measurements is not None and attention is not None
    assert measurements.phase_timing == "cpu_wall_clock"
    assert len(calls) == 4  # One warmup, two measured updates and one separate trace.
    measured_batches = [sample for group in calls[1:3] for sample in group]
    scored = sum(sample.targets.ne(IGNORE_INDEX).sum().item() for sample in measured_batches)
    positions = sum(sample.inputs.numel() for sample in measured_batches)
    assert measurements.scored_tokens == scored and measurements.input_positions == positions
    assert 1 < scored <= positions
    assert measurements.training_tokens_per_second == pytest.approx(scored / measurements.elapsed_seconds)
    assert all(value > 0 for value in (
        measurements.forward_ms_per_update, measurements.backward_ms_per_update,
        measurements.optimizer_ms_per_update, measurements.data_ms_per_update,
    ))
    assert measurements.peak_allocated_cuda_bytes is None
    assert measurements.peak_reserved_cuda_bytes is None
    assert result.hardware["cuda_free_bytes_at_start"] is None
    assert measurements.parameter_bytes == 4 * DecoderLM(model).parameter_count()
    assert measurements.optimizer_state_bytes > measurements.parameter_bytes
    assert measurements.estimated_training_matmul_flops == sum(
        estimated_training_flops(model, *sample.inputs.shape, activation_checkpointing=False)
        for sample in measured_batches
    )
    assert attention.activities == ["CPU"]
    assert attention.batch_shapes == [tuple(sample.inputs.shape) for sample in calls[-1]]
    assert set(attention.backends) & {"flash_cpu", "math"}
    assert "aten::scaled_dot_product_attention" in attention.operators
    assert json.loads(trace.read_text())["traceEvents"]
    with pytest.raises(FileExistsError, match="trace path already exists"):
        profile_training(data, model, training, ProfileConfig(1, 1), trace_path=trace)


def test_profile_records_actual_reference_fallback(data: PreparedData) -> None:
    with sdpa_kernel([]):
        report = profile_training(data, model_for(data), TrainingConfig(max_steps=1), ProfileConfig(1, 1))
    assert report.status == "ok" and report.attention is not None
    assert report.attention.backends == ["reference_fallback"]
    assert SDPA_FALLBACK_EVENT in report.attention.operators


@pytest.mark.parametrize(("attempt", "stage"), [(1, "warmup"), (2, "measurement"), (3, "trace")])
def test_oom_is_reported_with_stage_and_completed_metrics(
    attempt: int, stage: str, data: PreparedData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = 0
    update = benchmark._Trainer.update

    def fail_at(self, batches, rate, **kwargs):
        nonlocal count
        count += 1
        if count == attempt:
            if "measure_phase" in kwargs:
                with kwargs["measure_phase"]("forward"):
                    raise torch.OutOfMemoryError("simulated allocator OOM")
            raise torch.OutOfMemoryError("simulated allocator OOM")
        return update(self, batches, rate, **kwargs)

    monkeypatch.setattr(benchmark._Trainer, "update", fail_at)
    report = profile_training(data, model_for(data), TrainingConfig(max_steps=1), ProfileConfig(1, 1))
    assert report.status == "oom" and report.oom is not None
    assert report.oom["stage"] == stage
    assert report.oom["message"] == "simulated allocator OOM"
    assert (report.measurements is not None) == (stage == "trace")
    assert report.attention is None
    if stage == "measurement":
        assert report.oom["phase"] == "forward"

    monkeypatch.setattr(benchmark._Trainer, "update", update)
    retry = profile_training(data, model_for(data), TrainingConfig(max_steps=1), ProfileConfig(1, 1))
    assert retry.status == "ok"


def test_unrelated_runtime_errors_are_not_reported_as_oom(
    data: PreparedData, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(benchmark._Trainer, "update", broken)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        profile_training(data, model_for(data), TrainingConfig(max_steps=1), ProfileConfig(1, 1))


def test_cli_emits_machine_readable_profile(
    data: PreparedData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "run.toml"
    config.write_text(
        '[model]\ncontext_length=8\nd_model=16\nnum_heads=4\nnum_layers=1\nffn_dim=24\n'
        '[training]\nmax_steps=1\noptimizer="sgd"\n'
    )
    monkeypatch.setattr(sys, "argv", [
        "ette", "profile", "--data", str(data.directory), "--config", str(config),
        "--warmup-steps", "1", "--steps", "1",
    ])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["attention"]["backends"] == ["reference"]
    assert report["measurements"]["optimizer_state_bytes"] == 0
    assert report["profile"] == {"warmup_steps": 1, "measured_steps": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch environment")
@pytest.mark.parametrize("kv_heads", [None, 2])
def test_cuda_profile_records_events_allocator_and_sdpa_dispatch(
    data: PreparedData, kv_heads: int | None,
) -> None:
    model = replace(model_for(data), num_kv_heads=kv_heads)
    config = TrainingConfig(max_steps=1, device="cuda", micro_batch_size=1)
    report = profile_training(data, model, config, ProfileConfig(1, 1))
    assert report.status == "ok" and report.measurements is not None and report.attention is not None
    measurements = report.measurements
    assert measurements.phase_timing == "cuda_events"
    assert min(measurements.forward_ms_per_update, measurements.backward_ms_per_update,
               measurements.optimizer_ms_per_update) > 0
    assert measurements.peak_allocated_cuda_bytes is not None
    assert measurements.peak_reserved_cuda_bytes is not None
    assert 0 < measurements.peak_allocated_cuda_bytes <= measurements.peak_reserved_cuda_bytes
    assert report.hardware["cuda_total_bytes"]
    assert report.attention.backends and report.attention.operators
