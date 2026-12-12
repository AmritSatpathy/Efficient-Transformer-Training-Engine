import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal

import pytest
import torch
from torch import nn

from efficient_transformer_training_engine.data import IGNORE_INDEX
from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss
from efficient_transformer_training_engine.model.attention import CausalSelfAttention


@pytest.fixture
def config() -> DecoderConfig:
    return DecoderConfig(
        vocab_size=23, context_length=11, d_model=16, num_heads=4, num_layers=2, ffn_dim=24
    )


@pytest.fixture(autouse=True)
def seeded_cpu() -> Iterator[None]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"vocab_size": 0}, "vocab_size"),
        ({"context_length": 0}, "context_length"),
        ({"d_model": True}, "d_model"),
        ({"num_heads": 0}, "num_heads"),
        ({"num_heads": 3}, "divisible"),
        ({"num_layers": 0}, "num_layers"),
        ({"ffn_dim": -1}, "ffn_dim"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
        ({"tie_embeddings": 1}, "tie_embeddings"),
    ],
)
def test_config_validation(config: DecoderConfig, override: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(config, **override)


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_shape_and_parameter_count(config: DecoderConfig, tie_embeddings: bool) -> None:
    config = replace(config, tie_embeddings=tie_embeddings)
    model = DecoderLM(config)
    for tokens in (1, 5, config.context_length):
        inputs = torch.randint(config.vocab_size, (2, tokens))
        assert model(inputs).shape == (2, tokens, config.vocab_size)

    width, ffn_dim = config.d_model, config.ffn_dim
    attention = 4 * (width * width + width)
    ffn = width * ffn_dim + ffn_dim + ffn_dim * width + width
    block_norms = 4 * width
    embeddings = (config.vocab_size + config.context_length) * width
    lm_head = 0 if tie_embeddings else config.vocab_size * width
    expected = embeddings + config.num_layers * (attention + ffn + block_norms) + 2 * width + lm_head
    assert model.parameter_count() == expected
    assert (model.lm_head.weight is model.token_embeddings.weight) is tie_embeddings
    assert "future_mask" not in model.state_dict()


@pytest.mark.parametrize("shape", [(3,), (0, 4), (2, 0), (1, 12)])
def test_rejects_invalid_input_shape(config: DecoderConfig, shape: tuple[int, ...]) -> None:
    model = DecoderLM(config)
    with pytest.raises(ValueError, match="input_ids"):
        model(torch.zeros(shape, dtype=torch.long))


def test_causal_logits_are_prefix_invariant(config: DecoderConfig) -> None:
    model = DecoderLM(config).eval()
    inputs = torch.randint(config.vocab_size, (2, 8))
    prefix_length = 4
    changed = inputs.clone()
    changed[:, prefix_length:] = (changed[:, prefix_length:] + 1) % config.vocab_size

    with torch.no_grad():
        original = model(inputs)
        altered = model(changed)
        prefix_only = model(inputs[:, :prefix_length])
    torch.testing.assert_close(original[:, :prefix_length], altered[:, :prefix_length])
    torch.testing.assert_close(original[:, :prefix_length], prefix_only)
    assert not torch.allclose(original[:, prefix_length:], altered[:, prefix_length:])


def test_attention_matches_hand_calculation() -> None:
    attention = CausalSelfAttention(d_model=2, num_heads=1, dropout=0).double()
    with torch.no_grad():
        identity = torch.eye(2, dtype=torch.float64)
        attention.qkv.weight.copy_(identity.repeat(3, 1))
        attention.qkv.bias.zero_()
        attention.out_proj.weight.copy_(identity)
        attention.out_proj.bias.zero_()

    hidden = torch.tensor([[[2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]], dtype=torch.float64)
    actual = attention(hidden, torch.ones(3, 3, dtype=torch.bool).triu(1))
    second_weight = math.exp(1.0 / math.sqrt(2))
    expected = torch.tensor(
        [[2.0, 0.0], [2.0 / (1 + second_weight), second_weight / (1 + second_weight)]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(actual[0, :2], expected, atol=1e-12, rtol=1e-12)


def test_attention_matches_pytorch_outputs_and_gradients() -> None:
    width, heads, tokens = 12, 3, 5
    attention = CausalSelfAttention(width, heads, dropout=0).double()
    reference = nn.MultiheadAttention(width, heads, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        reference.in_proj_weight.copy_(attention.qkv.weight)
        reference.in_proj_bias.copy_(attention.qkv.bias)
        reference.out_proj.load_state_dict(attention.out_proj.state_dict())

    mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1)
    inputs = torch.randn(2, tokens, width, dtype=torch.float64, requires_grad=True)
    actual = attention(inputs, mask)
    expected, _ = reference(inputs, inputs, inputs, attn_mask=mask, need_weights=False)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)

    grad_output = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (inputs, *attention.parameters()), grad_output)
    expected_grads = torch.autograd.grad(expected, (inputs, *reference.parameters()), grad_output)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-10)


def test_backward_reaches_embeddings_blocks_and_head(config: DecoderConfig) -> None:
    model = DecoderLM(replace(config, tie_embeddings=False))
    batch = torch.randint(config.vocab_size, (3, 7))
    loss = next_token_loss(model(batch[:, :-1]), batch[:, 1:])
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    key_weights = (
        model.token_embeddings.weight,
        model.position_embeddings.weight,
        model.lm_head.weight,
        *(block.attention.qkv.weight for block in model.blocks),
        *(block.ffn_up.weight for block in model.blocks),
    )
    for weight in key_weights:
        assert weight.grad is not None and torch.count_nonzero(weight.grad) > 0


def test_tied_gradient_combines_input_and_output_paths(config: DecoderConfig) -> None:
    tied = DecoderLM(config)
    untied = DecoderLM(replace(config, tie_embeddings=False))
    untied.load_state_dict(tied.state_dict())
    batch = torch.randint(config.vocab_size, (2, 6))

    tied_logits, untied_logits = tied(batch[:, :-1]), untied(batch[:, :-1])
    torch.testing.assert_close(tied_logits, untied_logits)
    next_token_loss(tied_logits, batch[:, 1:]).backward()
    next_token_loss(untied_logits, batch[:, 1:]).backward()
    embed_grad = untied.token_embeddings.weight.grad
    head_grad = untied.lm_head.weight.grad
    assert embed_grad is not None and head_grad is not None
    torch.testing.assert_close(tied.token_embeddings.weight.grad, embed_grad + head_grad)


def test_dropout_respects_training_mode(config: DecoderConfig) -> None:
    model = DecoderLM(replace(config, dropout=0.5))
    tokens = torch.randint(config.vocab_size, (2, 6))
    assert not torch.equal(model(tokens), model(tokens))
    model.eval()
    torch.testing.assert_close(model(tokens), model(tokens), rtol=0, atol=0)


def test_initialization_is_seeded_with_scaled_residuals(config: DecoderConfig) -> None:
    model = DecoderLM(config)
    torch.manual_seed(42)
    repeat = DecoderLM(config)
    assert torch.equal(model.token_embeddings.weight, repeat.token_embeddings.weight)
    for actual, expected in zip(model.parameters(), repeat.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for block in model.blocks:
        assert block.attention.qkv.weight.std().item() == pytest.approx(0.02, rel=0.2)
        expected_std = 0.02 / math.sqrt(2 * config.num_layers)
        assert block.attention.out_proj.weight.std().item() == pytest.approx(expected_std, rel=0.2)
        assert block.ffn_down.weight.std().item() == pytest.approx(expected_std, rel=0.2)
        torch.testing.assert_close(block.attention.qkv.bias, torch.zeros(3 * config.d_model))
        torch.testing.assert_close(block.ffn_norm.weight, torch.ones(config.d_model))
        torch.testing.assert_close(block.ffn_norm.bias, torch.zeros(config.d_model))


def test_cross_entropy_scores_each_valid_target_without_shifting_again() -> None:
    logits = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[-1.0, 1.0], [0.5, -0.5]]], requires_grad=True)
    targets = torch.tensor([[1, IGNORE_INDEX], [0, 1]])
    valid = [(0, 0, 1), (1, 0, 0), (1, 1, 1)]
    expected_losses = torch.stack(
        [logits[b, t].logsumexp(0) - logits[b, t, label] for b, t, label in valid]
    )
    loss_sum = next_token_loss(logits, targets, reduction="sum")
    loss_mean = next_token_loss(logits, targets)
    torch.testing.assert_close(loss_sum, expected_losses.sum())
    torch.testing.assert_close(loss_mean, expected_losses.mean())
    loss_mean.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad[0, 1], torch.zeros(2))
    assert torch.count_nonzero(logits.grad) == 6


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_all_ignored_targets_have_zero_loss_and_gradient(
    reduction: Literal["mean", "sum"],
) -> None:
    logits = torch.randn(1, 3, 4, requires_grad=True)
    targets = torch.full((1, 3), IGNORE_INDEX)
    loss = next_token_loss(logits, targets, reduction=reduction)
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_loss_rejects_mismatched_target_shape() -> None:
    with pytest.raises(ValueError, match="expected logits"):
        next_token_loss(torch.ones(2, 3, 4), torch.ones(2, 4, dtype=torch.long))
