import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Literal

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss
from efficient_transformer_training_engine.model.decoder import DecoderBlock
from efficient_transformer_training_engine.model.normalization import NORM_EPS, RMSNorm


@pytest.fixture(autouse=True)
def seeded_cpu() -> Iterator[None]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


def test_rmsnorm_matches_pytorch_outputs_and_gradients() -> None:
    norm = RMSNorm(4).double()
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, 1.5, -0.5, 2.0], dtype=torch.float64))
    inputs = torch.randn(2, 4, 3, dtype=torch.float64).transpose(1, 2)
    inputs[0, 0].zero_()
    inputs.requires_grad_()
    expected = F.rms_norm(inputs, (4,), norm.weight, eps=NORM_EPS)
    actual = norm(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    upstream = torch.randn_like(actual)
    leaves = (inputs, norm.weight)
    torch.testing.assert_close(
        torch.autograd.grad(actual, leaves, upstream),
        torch.autograd.grad(expected, leaves, upstream),
        rtol=1e-12,
        atol=1e-12,
    )


def test_normalization_choices_on_a_constant_vector() -> None:
    config = DecoderConfig(23, 8, 4, 2, 1, 8)
    inputs = torch.full((1, 2, 4), 3.0, dtype=torch.float64)
    layernorm = DecoderLM(config).double().final_norm
    rmsnorm = DecoderLM(replace(config, normalization="rmsnorm")).double().final_norm
    torch.testing.assert_close(layernorm(inputs), torch.zeros_like(inputs))
    torch.testing.assert_close(rmsnorm(inputs), inputs / math.sqrt(9 + NORM_EPS))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm_promotes_reduced_precision_before_squaring(dtype: torch.dtype) -> None:
    norm = RMSNorm(4)
    inputs = torch.tensor([[30_000, -40_000, 8_000, 3_000], [0, 0, 0, 0]], dtype=dtype)
    actual = norm(inputs)
    expected = F.rms_norm(inputs.float(), (4,), norm.weight, eps=NORM_EPS).to(dtype)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("feedforward", ["gelu", "swiglu"])
def test_ffn_matches_reference_outputs_and_gradients(
    feedforward: Literal["gelu", "swiglu"],
) -> None:
    block = DecoderBlock(DecoderConfig(23, 8, 8, 2, 1, 5, feedforward=feedforward)).double()
    inputs = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    actual = block._feed_forward(inputs)

    value = F.linear(inputs, block.ffn_up.weight, block.ffn_up.bias)
    layers = [block.ffn_up, block.ffn_down]
    if block.ffn_gate is not None:
        gate = F.linear(inputs, block.ffn_gate.weight, block.ffn_gate.bias)
        expected_hidden = gate * torch.sigmoid(gate) * value
        layers.append(block.ffn_gate)
    else:
        expected_hidden = value * (1.0 + torch.erf(value / math.sqrt(2.0))) / 2.0
    expected = F.linear(expected_hidden, block.ffn_down.weight, block.ffn_down.bias)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    parameters = tuple(parameter for layer in layers for parameter in layer.parameters())
    leaves = (inputs, *parameters)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, leaves, upstream),
        torch.autograd.grad(expected, leaves, upstream),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("normalization", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize(("feedforward", "width", "ffn_parameters"), [
    ("gelu", 128, 8_352),
    ("swiglu", 85, 8_362),
])
def test_model_variants_are_independent_and_have_expected_parameter_counts(
    normalization: Literal["layernorm", "rmsnorm"],
    feedforward: Literal["gelu", "swiglu"],
    width: int,
    ffn_parameters: int,
) -> None:
    config = DecoderConfig(
        512, 32, 32, 4, 2, width, normalization=normalization, feedforward=feedforward
    )
    model = DecoderLM(config)
    norm_type = RMSNorm if normalization == "rmsnorm" else nn.LayerNorm
    assert isinstance(model.final_norm, norm_type)
    for block in model.blocks:
        assert isinstance(block.attention_norm, norm_type)
        assert isinstance(block.ffn_norm, norm_type)
        assert (block.ffn_gate is not None) == (feedforward == "swiglu")
        projections = [p for p in (block.ffn_up, block.ffn_down, block.ffn_gate) if p is not None]
        assert all(projection.bias is not None for projection in projections)
        actual_ffn = sum(p.numel() for projection in projections for p in projection.parameters())
        assert actual_ffn == ffn_parameters
    expected = 42_880
    if normalization == "rmsnorm":
        expected -= 160
    if feedforward == "swiglu":
        expected += 20
    assert model.parameter_count() == expected

    inputs = torch.randint(config.vocab_size, (2, 7))
    logits = model(inputs[:, :-1])
    assert logits.shape == (2, 6, 512)
    next_token_loss(logits, inputs[:, 1:]).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    for block in model.blocks:
        if block.ffn_gate is not None:
            assert block.ffn_gate.weight.grad is not None
            assert torch.count_nonzero(block.ffn_gate.weight.grad) > 0


def test_invalid_normalization_choice() -> None:
    with pytest.raises(ValueError, match="normalization"):
        DecoderConfig(23, 8, 4, 2, 1, 8, normalization="batchnorm")  # type: ignore[arg-type]


def test_invalid_feedforward_choice() -> None:
    with pytest.raises(ValueError, match="feedforward"):
        DecoderConfig(23, 8, 4, 2, 1, 8, feedforward="relu")  # type: ignore[arg-type]
