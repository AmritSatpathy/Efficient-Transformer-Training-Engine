"""Tensor byte counts, dense-equivalent FLOPs, and attention trace evidence."""

from collections.abc import Iterable

from torch import Tensor

from ..model import DecoderConfig
from ..model.attention import SDPA_FALLBACK_EVENT

_SDPA_OPERATORS = {
    "aten::_scaled_dot_product_flash_attention_for_cpu": "flash_cpu",
    "aten::_scaled_dot_product_flash_attention": "flash_cuda",
    "aten::_scaled_dot_product_efficient_attention": "efficient",
    "aten::_scaled_dot_product_cudnn_attention": "cudnn",
    "aten::_scaled_dot_product_attention_math": "math",
    "aten::_scaled_dot_product_fused_attention_overrideable": "overrideable",
    SDPA_FALLBACK_EVENT: "reference_fallback",
}


def attention_evidence(events: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return recognized backends and the recorded attention operator names."""
    operators = sorted({
        event for event in events
        if "scaled_dot_product" in event or event == SDPA_FALLBACK_EVENT
    })
    return sorted({_SDPA_OPERATORS[name] for name in operators if name in _SDPA_OPERATORS}), operators


def tensor_bytes(value: object) -> int:
    """Count logical bytes of tensors in nested optimizer state values."""
    if isinstance(value, Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(child) for child in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(child) for child in value)
    return 0


def estimated_training_flops(
    config: DecoderConfig, batch: int, tokens: int, *, activation_checkpointing: bool
) -> int:
    """Estimate dense-equivalent training matmul FLOPs for one padded batch."""
    width = config.d_model
    kv_heads = config.num_heads if config.num_kv_heads is None else config.num_kv_heads
    kv_width = kv_heads * (width // config.num_heads)
    attention_weights = width * (width + 2 * kv_width) + width * width
    ffn_projections = 3 if config.feedforward == "swiglu" else 2
    ffn_weights = ffn_projections * width * config.ffn_dim
    positions = batch * tokens
    block_forward = 2 * positions * (attention_weights + ffn_weights) + 4 * positions * tokens * width
    blocks_forward = config.num_layers * block_forward
    head_forward = 2 * positions * width * config.vocab_size
    return 3 * (blocks_forward + head_forward) + (blocks_forward if activation_checkpointing else 0)
