"""Memory-mapped next-token samples and deterministic PyTorch loaders."""

import random
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .._constants import IGNORE_INDEX
from .tokenization import PAD_ID

TOKEN_DTYPE = np.dtype("<u4")


class Sample(NamedTuple):
    inputs: torch.Tensor
    targets: torch.Tensor


class PackedDataset(Dataset[Sample]):
    """Stride by one window while retaining all adjacent token transitions."""

    def __init__(self, path: Path, token_count: int, context_length: int) -> None:
        if type(context_length) is not int or context_length < 1:
            raise ValueError("context_length must be a positive integer")
        if token_count < 2:
            raise ValueError("Packing requires at least two tokens")
        self.path = path
        self.token_count = token_count
        self.context_length = context_length
        self._tokens: np.memmap | None = None

    def __len__(self) -> int:
        return (self.token_count - 2) // self.context_length + 1

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._tokens is None:
            self._tokens = np.memmap(
                self.path, dtype=TOKEN_DTYPE, mode="r", shape=(self.token_count,)
            )

        start = index * self.context_length
        window = self._tokens[start : start + self.context_length + 1]
        token_ids = torch.from_numpy(window.astype(np.int64))
        inputs = torch.full((self.context_length,), PAD_ID, dtype=torch.long)
        targets = torch.full((self.context_length,), IGNORE_INDEX, dtype=torch.long)
        valid = len(token_ids) - 1
        input_count = min(len(token_ids), self.context_length)
        inputs[:input_count] = token_ids[:input_count]
        targets[:valid] = token_ids[1:]
        return Sample(inputs, targets)

    def __getstate__(self) -> dict[str, object]:
        # Spawned workers reopen the file instead of serializing the mapped corpus.
        return {**self.__dict__, "_tokens": None}


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(
    dataset: Dataset[Sample],
    *,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[Sample]:
    """Create a reproducible loader given the same seed and iteration history."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
        worker_init_fn=_seed_worker,
        pin_memory=pin_memory,
    )
