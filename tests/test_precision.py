from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import pytest
import torch
from torch import nn

from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss
from efficient_transformer_training_engine.model import decoder
from efficient_transformer_training_engine.training.precision import resolve_precision, scaled_optimizer_step


@pytest.mark.parametrize("requested", ["fp16", "bf16"])
def test_cpu_mixed_precision_requires_explicit_fallback(requested: Literal["fp16", "bf16"]) -> None:
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="requires an available CUDA device"):
        resolve_precision(requested, cpu, allow_fallback=False)
    policy = resolve_precision(requested, cpu, allow_fallback=True)
    assert policy.mode == "fp32"
    assert policy.fallback_reason and requested in policy.fallback_reason


def test_bf16_gate_queries_native_support_on_selected_device(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    requested_device = torch.device("cuda", 1)

    @contextmanager
    def selected(device: torch.device) -> Iterator[None]:
        calls.append(device)
        yield

    def unsupported(*, including_emulation: bool) -> bool:
        assert not including_emulation
        return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.amp.autocast_mode, "is_autocast_available", lambda device: device == "cuda")
    monkeypatch.setattr(torch.cuda, "device", selected)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", unsupported)
    with pytest.raises(ValueError, match="native bf16"):
        resolve_precision("bf16", requested_device, allow_fallback=False)
    assert calls == [requested_device]
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: not including_emulation)
    assert resolve_precision("bf16", requested_device, allow_fallback=False).mode == "bf16"


def test_scaled_accumulation_unscales_before_clipping() -> None:
    parameter = nn.Parameter(torch.tensor([1.0, 3.0]))
    reference = nn.Parameter(parameter.detach().clone())
    scaler = torch.amp.GradScaler("cpu", init_scale=32.0, growth_interval=1)
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    expected_optimizer = torch.optim.SGD([reference], lr=0.1)
    examples = torch.tensor([[4.0, 8.0], [1.0, 2.0], [4.0, 2.0]])

    for micro in (examples[:1], examples[1:]):
        scaler.scale((micro @ parameter).sum() / len(examples)).backward()
    (examples @ reference).mean().backward()
    expected_norm = torch.nn.utils.clip_grad_norm_([reference], 1.0)
    expected_optimizer.step()

    norm, skipped, scale = scaled_optimizer_step(
        optimizer, [parameter], scaler, max_grad_norm=1.0, finite_loss=True
    )
    assert norm == pytest.approx(expected_norm.item())
    assert not skipped and scale == 32.0 and scaler.get_scale() == 64.0
    torch.testing.assert_close(parameter, reference, atol=0, rtol=0)
    torch.testing.assert_close(parameter.grad, reference.grad, atol=0, rtol=0)


@pytest.mark.parametrize("initial_scale", [8.0, 0.5])
def test_detected_overflow_skips_the_optimizer_and_backs_off(initial_scale: float) -> None:
    parameter = nn.Parameter(torch.tensor([2.0, -1.0]))
    initial = parameter.detach().clone()
    scaler = torch.amp.GradScaler("cpu", init_scale=initial_scale)
    optimizer = torch.optim.AdamW([parameter], lr=0.05, weight_decay=0.1)
    scaler.scale(parameter.sum()).backward()
    assert parameter.grad is not None
    parameter.grad[0] = float("inf")

    norm, skipped, scale = scaled_optimizer_step(
        optimizer, [parameter], scaler, max_grad_norm=1.0, finite_loss=False
    )
    assert norm is None and skipped and scale == initial_scale
    assert scaler.get_scale() == initial_scale / 2
    assert not optimizer.state
    torch.testing.assert_close(parameter, initial, atol=0, rtol=0)


def test_finite_gradient_norm_overflow_does_not_apply_an_update() -> None:
    parameter = nn.Parameter(torch.ones(2))
    scaler = torch.amp.GradScaler("cpu", init_scale=8)
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    scaler.scale(parameter.sum()).backward()
    assert parameter.grad is not None
    parameter.grad.fill_(1e30)

    with pytest.raises(FloatingPointError, match="non-finite gradient norm"):
        scaled_optimizer_step(optimizer, [parameter], scaler, max_grad_norm=1.0, finite_loss=True)
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones(2), atol=0, rtol=0)


@pytest.mark.parametrize("positions", ["learned", "rope"])
def test_checkpointing_preserves_outputs_gradients_and_dropout_rng(
    positions: Literal["learned", "rope"],
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        config = DecoderConfig(
            31, 8, 16, 4, 2, 20, dropout=0.3, num_kv_heads=2,
            position_encoding=positions, normalization="rmsnorm", feedforward="swiglu",
        )
        ordinary = DecoderLM(config)
        checkpointed = DecoderLM(config, activation_checkpointing=True)
        checkpointed.load_state_dict(ordinary.state_dict())
        block_calls = []
        checkpointed.blocks[0].register_forward_pre_hook(lambda *_: block_calls.append(1))
        batch = torch.randint(31, (2, 7))
        saved_rng = torch.get_rng_state()

        expected = ordinary(batch[:, :-1])
        next_token_loss(expected, batch[:, 1:]).backward()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(saved_rng)
        actual = checkpointed(batch[:, :-1])
        next_token_loss(actual, batch[:, 1:]).backward()
        actual_rng = torch.get_rng_state()

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_rng, expected_rng, atol=0, rtol=0)
    assert len(block_calls) == 2
    for parameter, expected_parameter in zip(checkpointed.parameters(), ordinary.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad, atol=0, rtol=0)


def test_checkpointing_bypasses_eval_and_no_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("evaluation or a no-grad forward attempted to checkpoint a block")

    monkeypatch.setattr(decoder, "checkpoint", unexpected)
    model = DecoderLM(DecoderConfig(31, 8, 16, 4, 2, 20), activation_checkpointing=True)
    inputs = torch.zeros((1, 4), dtype=torch.long)
    with torch.no_grad():
        model(inputs)
    model.eval()
    model(inputs)
