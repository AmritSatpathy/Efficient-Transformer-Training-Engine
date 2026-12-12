from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from efficient_transformer_training_engine.data import IGNORE_INDEX, PackedDataset, make_loader
from efficient_transformer_training_engine.data.packing import TOKEN_DTYPE
from efficient_transformer_training_engine.data.tokenization import EOS_ID
from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss


@pytest.fixture
def single_cpu_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.usefixtures("single_cpu_thread")
def test_seeded_decoder_overfits_tiny_packed_batch(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    stream = np.asarray([2, 3, 4, EOS_ID] * 3, dtype=TOKEN_DTYPE)
    path = tmp_path / "tiny-train.bin"
    stream.tofile(path)
    dataset = PackedDataset(path, len(stream), context_length=8)
    batch = next(iter(make_loader(dataset, batch_size=2, seed=42)))
    assert batch.targets.ne(IGNORE_INDEX).sum(dim=1).tolist() == [8, 3]
    assert batch.inputs.shape == batch.targets.shape == (2, 8)
    config = DecoderConfig(
        vocab_size=16, context_length=8, d_model=24, num_heads=4, num_layers=2, ffn_dim=48
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = DecoderLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
        with torch.no_grad():
            initial = next_token_loss(model(batch.inputs), batch.targets).item()
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model(batch.inputs), batch.targets)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            final = next_token_loss(model(batch.inputs), batch.targets).item()

    record_property("initial_loss", initial)
    record_property("final_loss", final)
    assert final <= initial * 0.10, (initial, final)
