from typing import Any

import pytest
import torch
from torch import Tensor

from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM
from efficient_transformer_training_engine.training import GenerationConfig, generate_tokens


class ScriptedDecoder(DecoderLM):
    def __init__(self, scores: list[float], context: int = 3) -> None:
        super().__init__(DecoderConfig(len(scores), context, 4, 2, 1, 8))
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.contexts: list[list[int]] = []

    def forward(self, input_ids: Tensor) -> Tensor:
        assert not self.training
        assert not torch.is_grad_enabled()
        self.contexts.append(input_ids[0].tolist())
        return self.scores.expand(*input_ids.shape, -1)


@pytest.mark.parametrize(
    "settings",
    [
        {"max_new_tokens": -1}, {"temperature": float("inf")}, {"temperature": -1},
        {"top_k": 0}, {"top_p": 0}, {"top_p": 1.2}, {"seed": -1},
    ],
)
def test_invalid_generation_config(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GenerationConfig(**settings)


def test_greedy_crops_context_and_restores_mode() -> None:
    model = ScriptedDecoder([0, 1, 2, 3])
    tokens = generate_tokens(model, [1, 2, 1, 2], GenerationConfig(max_new_tokens=3))
    assert tokens == [3, 3, 3]
    assert model.contexts == [[2, 1, 2], [1, 2, 3], [2, 3, 3]]
    assert model.training


def test_eos_stops_and_pad_is_never_selected() -> None:
    model = ScriptedDecoder([10, 7, 0, 1])
    assert generate_tokens(model, [], GenerationConfig(), eos_id=1, pad_id=0) == [1]
    assert model.contexts == [[1]]
    with pytest.raises(ValueError, match="seed the context"):
        generate_tokens(model, [], GenerationConfig())
    with pytest.raises(ValueError, match="outside"):
        generate_tokens(model, [4], GenerationConfig())


def test_temperature_uses_local_seeded_distribution() -> None:
    logits = [-1.0, 0.5, 1.0, 2.0]
    model = ScriptedDecoder(logits)
    config = GenerationConfig(max_new_tokens=24, temperature=0.5, seed=84)
    probabilities = (torch.tensor(logits, dtype=torch.float64) / config.temperature).softmax(0)
    expected_generator = torch.Generator().manual_seed(config.seed)
    expected = [torch.multinomial(probabilities, 1, generator=expected_generator).item() for _ in range(24)]
    global_rng = torch.get_rng_state()
    actual = generate_tokens(model, [0], config)
    assert actual == expected == generate_tokens(model, [0], config)
    assert torch.equal(global_rng, torch.get_rng_state())
    assert actual != generate_tokens(model, [0], GenerationConfig(24, 2.0, seed=84))


@pytest.mark.parametrize("filters", [{"top_k": 2}, {"top_p": 0.8}])
def test_top_k_and_top_p_keep_the_smallest_expected_support(filters: dict[str, Any]) -> None:
    logits = torch.tensor([0.45, 0.40, 0.10, 0.05]).log().tolist()
    model = ScriptedDecoder(logits)
    result = generate_tokens(
        model, [0], GenerationConfig(max_new_tokens=64, temperature=1.0, seed=57, **filters)
    )
    assert set(result) == {0, 1}


def test_combined_top_k_then_top_p_renormalizes() -> None:
    model = ScriptedDecoder(torch.tensor([0.45, 0.40, 0.10, 0.05]).log().tolist())
    config = GenerationConfig(max_new_tokens=10, temperature=1.0, top_k=2, top_p=0.5)
    assert generate_tokens(model, [0], config) == [0] * 10
