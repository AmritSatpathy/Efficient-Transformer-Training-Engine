"""Autoregressive decoding for the baseline decoder."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ..model import DecoderLM


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("top_k must be a positive integer when set")
        if type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if (
            type(self.temperature) not in (int, float)
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be finite and nonnegative")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")


def _choose_token(logits: Tensor, config: GenerationConfig, generator: torch.Generator) -> int:
    if config.temperature == 0:
        return int(logits.argmax().item())
    scores = logits.to(torch.float64)
    temperature = max(config.temperature, torch.finfo(scores.dtype).tiny)
    scores = (scores - scores.max()) / temperature
    token_ids = None
    if config.top_k is not None:
        scores, token_ids = scores.topk(min(config.top_k, scores.numel()))
    elif config.top_p < 1:
        scores, token_ids = scores.sort(descending=True)
    probabilities = scores.softmax(dim=-1)
    if config.top_p < 1:
        previous_mass = probabilities.cumsum(dim=-1) - probabilities
        probabilities.masked_fill_(previous_mass >= config.top_p, 0)
    index = int(torch.multinomial(probabilities, 1, generator=generator).item())
    return index if token_ids is None else int(token_ids[index].item())


@torch.inference_mode()
def generate_tokens(
    model: DecoderLM,
    prompt: Sequence[int],
    config: GenerationConfig,
    *,
    eos_id: int | None = None,
    pad_id: int | None = None,
) -> list[int]:
    """Return new token IDs, including an end-of-document token if generated."""
    vocab_size = model.config.vocab_size
    if any(type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in prompt):
        raise ValueError("prompt token ID is outside the model vocabulary")
    for token_id in (eos_id, pad_id):
        if token_id is not None and (type(token_id) is not int or not 0 <= token_id < vocab_size):
            raise ValueError("special token ID is outside the model vocabulary")
    if pad_id is not None and (pad_id == eos_id or vocab_size == 1):
        raise ValueError("pad_id must leave an eligible token and differ from eos_id")
    context_length = model.config.context_length
    history = list(prompt[-context_length:])
    if not history:
        if eos_id is None:
            raise ValueError("generation needs a prompt or an EOS token to seed the context")
        history.append(eos_id)
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(config.seed)
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(config.max_new_tokens):
            context = torch.tensor([history[-context_length:]], dtype=torch.long, device=device)
            logits = model(context)[0, -1].clone()
            if pad_id is not None:
                logits[pad_id] = -torch.inf
            token = _choose_token(logits, config, generator)
            generated.append(token)
            if token == eos_id:
                break
            history.append(token)
    finally:
        model.train(was_training)
    return generated
