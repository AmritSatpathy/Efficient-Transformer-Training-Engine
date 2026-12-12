import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM
from efficient_transformer_training_engine.model.attention import CausalSelfAttention
from efficient_transformer_training_engine.model.rotary import apply_rotary, rotary_factors


@pytest.fixture(autouse=True)
def seeded_cpu() -> Iterator[None]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"num_kv_heads": 0}, "num_kv_heads"),
        ({"num_kv_heads": 5}, "num_kv_heads"),
        ({"num_kv_heads": True}, "num_kv_heads"),
        ({"num_kv_heads": 2.0}, "num_kv_heads"),
        ({"num_kv_heads": 3}, "divisible by num_kv_heads"),
        ({"position_encoding": "invalid"}, "position_encoding"),
        ({"d_model": 12, "position_encoding": "rope"}, "even attention head dimension"),
    ],
)
def test_variant_configuration_validation(overrides: dict[str, Any], error: str) -> None:
    config = DecoderConfig(23, 9, 16, 4, 2, 32)
    with pytest.raises(ValueError, match=error):
        replace(config, **overrides)


def test_learned_positions_accept_an_odd_head_dimension() -> None:
    config = DecoderConfig(23, 9, 12, 4, 1, 24, num_kv_heads=2)
    assert DecoderLM(config)(torch.ones((1, 3), dtype=torch.long)).shape == (1, 3, 23)


def _complex_rotation(heads: Tensor) -> Tensor:
    """Independent complex-number reference for the default positions and base."""
    n_positions, head_dim = heads.shape[-2:]
    frequencies = torch.tensor(
        [10_000 ** (-2 * index / head_dim) for index in range(head_dim // 2)], dtype=heads.dtype
    )
    angles = torch.outer(torch.arange(n_positions, dtype=heads.dtype), frequencies)
    unit_complex = torch.polar(torch.ones_like(angles), angles)
    complex_heads = torch.view_as_complex(heads.contiguous().unflatten(-1, (-1, 2)))
    return torch.view_as_real(complex_heads * unit_complex).flatten(-2)


@pytest.mark.parametrize("kv_heads", [4, 2, 1])
@pytest.mark.parametrize("use_rotary", [False, True])
def test_attention_matches_sdpa_outputs_and_gradients(kv_heads: int, use_rotary: bool) -> None:
    batch, tokens, width, heads = 2, 5, 16, 4
    head_dim = width // heads
    attention = CausalSelfAttention(width, heads, 0.0, num_kv_heads=kv_heads).double()
    inputs = torch.randn(batch, width, tokens, dtype=torch.float64).transpose(1, 2).requires_grad_()
    mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1)
    rotary = rotary_factors(torch.arange(tokens), head_dim, inputs.dtype) if use_rotary else None
    actual = attention(inputs, mask, rotary)

    # Project the three blocks independently, then expand K/V only in the reference.
    projections = []
    offset = 0
    for head_count in (heads, kv_heads, kv_heads):
        projected_width = head_dim * head_count
        rows = slice(offset, offset + projected_width)
        projected = F.linear(inputs, attention.qkv.weight[rows], attention.qkv.bias[rows])
        projections.append(projected.reshape(batch, tokens, head_count, head_dim).transpose(1, 2))
        offset += projected_width
    query, key, value = projections
    if use_rotary:
        query, key = _complex_rotation(query), _complex_rotation(key)
    repeat = heads // kv_heads
    expected = F.scaled_dot_product_attention(
        query, key.repeat_interleave(repeat, dim=1), value.repeat_interleave(repeat, dim=1),
        is_causal=True,
    )
    expected = attention.out_proj(expected.transpose(1, 2).reshape(batch, tokens, width))
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    upstream = torch.randn_like(actual)
    leaves = (inputs, *attention.parameters())
    grads = torch.autograd.grad(actual, leaves, upstream)
    reference_grads = torch.autograd.grad(expected, leaves, upstream)
    torch.testing.assert_close(grads, reference_grads, rtol=1e-10, atol=1e-12)


def test_rotary_adjacent_pairs_and_frequencies() -> None:
    positions = torch.tensor([0, 1, 7])
    heads = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64).expand(1, 1, 3, 4)
    actual = apply_rotary(heads, rotary_factors(positions, 4, heads.dtype))
    expected = torch.tensor(
        [[math.cos(p), math.sin(p), -math.sin(p / 100), math.cos(p / 100)] for p in positions.tolist()],
        dtype=torch.float64,
    )
    torch.testing.assert_close(actual[0, 0], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rotary_preserves_norm_and_dtype(dtype: torch.dtype) -> None:
    heads = torch.randn(2, 3, 4, 8, dtype=dtype)
    positions = torch.tensor([0, 1, 39, 1024])
    rotated = apply_rotary(heads, rotary_factors(positions, 8, dtype))
    assert rotated.dtype == heads.dtype and rotated.shape == heads.shape
    torch.testing.assert_close(rotated.norm(dim=-1), heads.norm(dim=-1))


def test_rotary_dot_product_depends_on_relative_position() -> None:
    first = torch.tensor([1, 5, 19])
    second = torch.tensor([5, 5, 2])
    q = torch.randn(2, 3, 3, 12, dtype=torch.float64)
    k = torch.randn_like(q)

    def rotate(x: Tensor, positions: Tensor) -> Tensor:
        return apply_rotary(x, rotary_factors(positions, x.shape[-1], x.dtype))

    dot = (rotate(q, first) * rotate(k, second)).sum(-1)
    relative = (q * rotate(k, second - first)).sum(-1)
    shifted = (rotate(q, first + 173) * rotate(k, second + 173)).sum(-1)
    torch.testing.assert_close(dot, relative, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(dot, shifted, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kv_heads", [None, 2, 1])
@pytest.mark.parametrize("positions", ["learned", "rope"])
def test_decoder_variants_preserve_causal_prefix(
    kv_heads: int | None, positions: Literal["learned", "rope"]
) -> None:
    config = DecoderConfig(23, 8, 16, 4, 2, 24, num_kv_heads=kv_heads, position_encoding=positions)
    model = DecoderLM(config).eval()
    inputs = torch.randint(config.vocab_size, (2, config.context_length))
    changed = inputs.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % config.vocab_size
    with torch.inference_mode():
        full = model(inputs)
        suffix_changed = model(changed)
        prefix = model(inputs[:, :4])
    assert full.shape == (2, 8, config.vocab_size)
    torch.testing.assert_close(full[:, :4], suffix_changed[:, :4])
    torch.testing.assert_close(full[:, :4], prefix)


@pytest.mark.parametrize(
    ("kv_heads", "attention_count", "learned_total"), [(4, 4224, 42880), (2, 3168, 40768), (1, 2640, 39712)]
)
@pytest.mark.parametrize("positions", ["learned", "rope"])
def test_smoke_profile_parameter_counts(
    kv_heads: int, attention_count: int, learned_total: int, positions: Literal["learned", "rope"]
) -> None:
    config = DecoderConfig(
        512, 32, 32, 4, 2, 128, num_kv_heads=kv_heads, position_encoding=positions
    )
    tied = DecoderLM(config)
    untied = DecoderLM(replace(config, tie_embeddings=False))
    assert sum(p.numel() for p in tied.blocks[0].attention.parameters()) == attention_count
    assert tied.blocks[0].attention.qkv.out_features == config.d_model + 2 * kv_heads * 8
    total = learned_total if positions == "learned" else learned_total - 32 * 32
    assert tied.parameter_count() == total
    assert untied.parameter_count() == total + config.vocab_size * config.d_model
    assert ("position_embeddings.weight" in tied.state_dict()) == (positions == "learned")
