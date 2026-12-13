from dataclasses import replace
from typing import Literal

import pytest
import torch
from torch.nn.attention import sdpa_kernel

from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss
from efficient_transformer_training_engine.model import attention
from efficient_transformer_training_engine.model.attention import CausalSelfAttention


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("positions", ["learned", "rope"])
def test_sdpa_decoder_matches_reference_outputs_and_gradients(
    kv_heads: int, positions: Literal["learned", "rope"],
) -> None:
    torch.manual_seed(18)
    config = DecoderConfig(31, 8, 16, 4, 2, 24, num_kv_heads=kv_heads, position_encoding=positions)
    reference = DecoderLM(config).double()
    optimized = DecoderLM(replace(config, attention_backend="sdpa")).double()
    optimized.load_state_dict(reference.state_dict())
    assert reference.future_mask is not None
    assert optimized.future_mask is None
    tokens = torch.randint(31, (2, 7))
    expected = reference(tokens[:, :-1])
    actual = optimized(tokens[:, :-1])
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    next_token_loss(expected, tokens[:, 1:]).backward()
    next_token_loss(actual, tokens[:, 1:]).backward()
    for actual_parameter, expected_parameter in zip(optimized.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad, rtol=1e-10, atol=1e-12)

    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % config.vocab_size
    with torch.no_grad():
        torch.testing.assert_close(optimized(tokens)[:, :4], optimized(changed)[:, :4])


def test_sdpa_supports_explicit_block_mask_and_disables_eval_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = []
    original = attention.F.scaled_dot_product_attention

    def capture(*args, **kwargs):
        observed.append((kwargs["dropout_p"], kwargs["is_causal"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(attention.F, "scaled_dot_product_attention", capture)
    reference = CausalSelfAttention(8, 2, 0.3)
    optimized = CausalSelfAttention(8, 2, 0.3, backend="sdpa")
    optimized.load_state_dict(reference.state_dict())
    inputs = torch.randn(2, 4, 8)
    mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
    mask[2, 0] = True
    optimized(inputs, None)
    optimized.eval()
    reference.eval()
    torch.testing.assert_close(optimized(inputs, mask), reference(inputs, mask))
    torch.testing.assert_close(optimized(inputs, mask), optimized(inputs, mask), rtol=0, atol=0)
    assert observed == [(0.3, True), (0.0, False), (0.0, False), (0.0, False)]


def test_unavailable_sdpa_falls_back_but_oom_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    reference = CausalSelfAttention(8, 2, 0.0, num_kv_heads=1)
    optimized = CausalSelfAttention(8, 2, 0.0, num_kv_heads=1, backend="sdpa")
    optimized.load_state_dict(reference.state_dict())
    inputs = torch.randn(2, 4, 8)
    with sdpa_kernel([]):
        torch.testing.assert_close(optimized(inputs, None), reference(inputs, None), rtol=0, atol=0)

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(attention.F, "scaled_dot_product_attention", oom)
    with pytest.raises(torch.OutOfMemoryError, match="simulated OOM"):
        optimized(inputs, None)
