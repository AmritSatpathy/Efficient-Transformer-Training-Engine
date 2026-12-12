from collections.abc import Iterator
from dataclasses import replace
from hashlib import sha256
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset, IterableDataset

from efficient_transformer_training_engine.data import (
    IGNORE_INDEX,
    SPLITS,
    TINYSTORIES_REVISION,
    PackedDataset,
    TinyStoriesConfig,
    make_loader,
    prepare_tinystories,
)
from efficient_transformer_training_engine.data import corpus, pipeline
from efficient_transformer_training_engine.data.packing import TOKEN_DTYPE
from efficient_transformer_training_engine.data.tokenization import (
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    encode_documents,
    train_tokenizer,
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"vocab_size": 257},
        {"train_documents": 0},
        {"validation_documents": -1},
        {"test_documents": True},
        {"split_seed": -1},
        {"split_seed": 2**64},
        {"revision": "main"},
    ],
)
def test_invalid_data_config(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TinyStoriesConfig(**overrides)


def test_split_caps_seed_and_full_validation_exclusion() -> None:
    evaluation = [f"Evaluation story {i}" for i in range(100)]
    training = ["  EVALUATION\t story 0  ", "Evaluation story 99", "Ｆirst", "First", "Second"]
    config = TinyStoriesConfig(train_documents=2, validation_documents=4, test_documents=4)
    result = corpus.select_documents(training, [*evaluation, *evaluation], config)
    assert [doc.text for doc in result["train"]] == ["Ｆirst", "Second"]
    fingerprint_sets = [{doc.fingerprint for doc in result[split]} for split in SPLITS]
    assert [len(fingerprints) for fingerprints in fingerprint_sets] == [2, 4, 4]
    assert len(set.union(*fingerprint_sets)) == 10
    assert corpus.document_fingerprint(evaluation[-1]) not in set.union(*fingerprint_sets)
    assert result == corpus.select_documents(training, evaluation, config)
    resized = corpus.select_documents(training, evaluation, replace(config, test_documents=6))
    assert resized["train"] == result["train"]
    assert resized["validation"] == result["validation"]
    assert resized["test"][:4] == result["test"]
    reseeded = corpus.select_documents(training, evaluation, replace(config, split_seed=123))
    assert reseeded["validation"] != result["validation"]
    assert reseeded["test"] != result["test"]


def test_split_rejects_insufficient_unique_documents() -> None:
    config = TinyStoriesConfig(train_documents=2, validation_documents=2, test_documents=2)
    with pytest.raises(ValueError, match="Requested 2 train documents"):
        corpus.select_documents(
            ["first", "FIRST", "\t", "story 2"],
            [f"story {i}" for i in range(100)],
            config,
        )
    with pytest.raises(ValueError, match=r"Requested 2 (validation|test) documents"):
        corpus.select_documents(["first", "second"], ["one", "one"], config)


def test_byte_bpe_round_trip_and_reserved_ids() -> None:
    tokenizer = train_tokenizer(["yellow garden", "yellow bird", "yellow garden"], 300)
    assert tokenizer.token_to_id(PAD_TOKEN) == PAD_ID
    assert tokenizer.token_to_id(EOS_TOKEN) == EOS_ID
    assert 258 < tokenizer.get_vocab_size() <= 300
    story = f"Élodie saw 🌻 {EOS_TOKEN} {PAD_TOKEN}"
    (ids,) = encode_documents(tokenizer, [story])
    assert tokenizer.decode(ids) == story
    assert ids[-1] == EOS_ID
    assert not {PAD_ID, EOS_ID}.intersection(ids[:-1])


@pytest.mark.parametrize("context", [1, 3, 4, 9])
def test_pack_scores_every_adjacent_pair_once(tmp_path: Path, context: int) -> None:
    stream = [10, 11, EOS_ID, 12, 13, EOS_ID, 14]
    path = tmp_path / "tokens.bin"
    np.array(stream, dtype=TOKEN_DTYPE).tofile(path)
    dataset = PackedDataset(path, len(stream), context)
    transitions = []
    for index in range(len(dataset)):
        inputs, targets = dataset[index]
        assert inputs.shape == targets.shape == (context,)
        assert inputs.dtype == targets.dtype == torch.long
        valid = targets.ne(IGNORE_INDEX)
        transitions.extend(zip(inputs[valid].tolist(), targets[valid].tolist(), strict=True))
    assert transitions == list(zip(stream[:-1], stream[1:], strict=True))
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_pad_final_window(tmp_path: Path) -> None:
    path = tmp_path / "tokens.bin"
    np.array([10, 11, EOS_ID], dtype=TOKEN_DTYPE).tofile(path)
    inputs, targets = PackedDataset(path, token_count=3, context_length=5)[0]
    assert inputs.tolist() == [10, 11, EOS_ID, PAD_ID, PAD_ID]
    assert targets.tolist() == [11, EOS_ID, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    with pytest.raises(ValueError, match="context_length"):
        PackedDataset(path, token_count=3, context_length=0)


@pytest.fixture
def local_parquet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    train = [" repeated yellow story ", "another yellow story", "a yellow bird"]
    official_eval = ["reserved_eval_only_phrase " * 8 + str(index) for index in range(30)]
    splits = {"train": [official_eval[-1], *train, train[0]], "validation": official_eval}
    for split, stories in splits.items():
        Dataset.from_dict({"text": stories}).to_parquet(str(tmp_path / f"{split}.parquet"))
    original_loader = corpus.load_dataset

    def load_fixture(
        repo: str, *, revision: str, split: str, streaming: bool
    ) -> IterableDataset:
        assert repo == corpus.TINYSTORIES_REPO
        assert revision == TINYSTORIES_REVISION
        assert streaming is True
        dataset = original_loader(
            "parquet",
            data_files=str(tmp_path / f"{split}.parquet"),
            split="train",
            streaming=True,
            cache_dir=str(tmp_path / "datasets-cache"),
        )
        assert isinstance(dataset, IterableDataset)
        return dataset

    monkeypatch.setattr(corpus, "load_dataset", load_fixture)
    return [story.strip() for story in train]


def test_prepare_cache_and_train_only_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_parquet: list[str]
) -> None:
    config = TinyStoriesConfig(
        train_documents=3, validation_documents=3, test_documents=2, vocab_size=400
    )
    expected_tokenizer = train_tokenizer(local_parquet, config.vocab_size)
    data = prepare_tinystories(config, tmp_path / "cache-a")
    assert data.manifest["vocab_size"] == expected_tokenizer.get_vocab_size()
    assert data.load_tokenizer().get_vocab() == expected_tokenizer.get_vocab()
    assert data.manifest["identity"]["source"] == corpus.TINYSTORIES_REPO
    assert data.manifest["identity"]["config"] == {
        "revision": TINYSTORIES_REVISION,
        "train_documents": 3,
        "validation_documents": 3,
        "test_documents": 2,
        "vocab_size": 400,
        "split_seed": 42,
    }

    for split, expected_count in zip(SPLITS, [3, 3, 2], strict=True):
        metadata = data.manifest["splits"][split]
        path = data.directory / f"{split}.bin"
        ids = np.fromfile(path, dtype=TOKEN_DTYPE)
        assert metadata["documents"] == (ids == EOS_ID).sum() == expected_count
        assert metadata["tokens"] == len(ids)
        assert metadata["token_sha256"] == sha256(path.read_bytes()).hexdigest()
        for context in (3, 7):
            dataset = data.dataset(split, context_length=context)
            assert sum(targets.ne(IGNORE_INDEX).sum().item() for _, targets in dataset) == len(ids) - 1

    rebuilt = prepare_tinystories(config, tmp_path / "cache-b")
    assert rebuilt.manifest == data.manifest

    def forbid_download(*_args: object, **_kwargs: object) -> Iterator[str]:
        pytest.fail("Existing cache attempted network ingestion")

    monkeypatch.setattr(pipeline, "stream_tinystories", forbid_download)
    assert prepare_tinystories(config, tmp_path / "cache-a") == data
    (data.directory / "validation.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="invalid validation token file length"):
        prepare_tinystories(config, tmp_path / "cache-a")


def test_failed_write_does_not_publish_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_parquet: list[str]
) -> None:
    config = TinyStoriesConfig(train_documents=3, validation_documents=2, test_documents=2)
    cache = tmp_path / "cache"

    def interrupted_write(*_args: object, **_kwargs: object) -> pipeline.SplitMetadata:
        raise OSError("simulated disk write failure")

    with monkeypatch.context() as failing:
        failing.setattr(pipeline, "_write_split", interrupted_write)
        with pytest.raises(OSError, match="simulated disk write failure"):
            prepare_tinystories(config, cache)
    assert list(cache.iterdir()) == []
    assert prepare_tinystories(config, cache).directory.is_dir()


@pytest.mark.parametrize("num_workers", [0, 2])
def test_seeded_loader_order(tmp_path: Path, num_workers: int) -> None:
    if num_workers:
        try:
            with Listener():
                pass
        except PermissionError:
            pytest.skip("PyTorch worker tensor transfer requires local socket IPC")
    path = tmp_path / "tokens.bin"
    np.arange(2, 42, dtype=TOKEN_DTYPE).tofile(path)
    dataset = PackedDataset(path, token_count=40, context_length=2)
    assert dataset[0].inputs.tolist() == [2, 3]

    def order(seed: int, *, shuffle: bool = True) -> list[int]:
        loader = make_loader(dataset, batch_size=3, shuffle=shuffle, seed=seed, num_workers=num_workers)
        return [start for batch in loader for start in batch.inputs[:, 0].tolist()]

    shuffled = order(42)
    assert shuffled == order(42)
    assert sorted(shuffled) == list(range(2, 42, 2))
    if not num_workers:
        assert shuffled != order(43)
        assert order(42, shuffle=False) == list(range(2, 42, 2))
