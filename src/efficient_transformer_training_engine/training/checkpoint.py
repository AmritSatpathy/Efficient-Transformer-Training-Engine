"""Atomic checkpoint I/O and RNG state for single-device training."""

import random
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch

from ..data import PreparedData
from ..model import DecoderConfig, DecoderLM

CHECKPOINT_FORMAT = 1


def resolve_device(name: str) -> torch.device:
    try:
        device = torch.device(name)
    except (RuntimeError, TypeError) as error:
        raise ValueError(f"invalid device {name!r}") from error
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type != "cuda":
        raise ValueError("device must be CPU or CUDA")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable")
    return torch.device("cuda", index)


def seed_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def capture_rng(device: torch.device) -> dict[str, Any]:
    kind, keys, offset, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), offset, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    kind, keys, offset, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), offset, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        torch.save(payload, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def read_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format at {path}")
    return payload


def decoder_payload(model: DecoderLM, data: PreparedData) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "model_config": asdict(model.config),
        "data_manifest": data.manifest,
        "model": model.state_dict(),
    }


def load_decoder(path: Path, data: PreparedData, device: str = "cpu") -> DecoderLM:
    """Load latest or best decoder weights with their matching dataset and tokenizer."""
    payload = read_checkpoint(path)
    if payload["data_manifest"] != data.manifest:
        raise ValueError("checkpoint dataset manifest does not match the supplied cache")
    model = DecoderLM(DecoderConfig(**payload["model_config"])).to(resolve_device(device))
    model.load_state_dict(payload["model"])
    return model.eval()
