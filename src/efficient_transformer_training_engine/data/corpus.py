"""Pinned TinyStories ingestion and document-level split selection."""

import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from typing import Literal

from datasets import load_dataset

TINYSTORIES_REPO = "roneneldan/TinyStories"
TINYSTORIES_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"

Split = Literal["train", "validation", "test"]
OfficialSplit = Literal["train", "validation"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class TinyStoriesConfig:
    train_documents: int = 1000
    validation_documents: int = 100
    test_documents: int = 100
    vocab_size: int = 8192
    split_seed: int = 42
    revision: str = TINYSTORIES_REVISION

    def __post_init__(self) -> None:
        for name in ("train_documents", "validation_documents", "test_documents"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.vocab_size) is not int or not 258 <= self.vocab_size <= 2**32:
            raise ValueError("vocab_size must be between 258 and 2**32")
        if type(self.split_seed) is not int or not 0 <= self.split_seed < 2**64:
            raise ValueError("split_seed must be an unsigned 64-bit integer")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision must be a full lowercase Hugging Face commit SHA")


@dataclass(frozen=True, slots=True)
class Document:
    fingerprint: bytes
    text: str


def stream_tinystories(revision: str, split: OfficialSplit) -> Iterator[str]:
    """Iterate official text rows without materializing the training corpus."""
    rows = load_dataset(TINYSTORIES_REPO, revision=revision, split=split, streaming=True)
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Expected a string text field in official TinyStories {split}")
        yield text


def document_fingerprint(text: str) -> bytes:
    canonical = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(canonical.encode("utf-8")).digest()


def unique_documents(texts: Iterable[str], seen: set[bytes]) -> Iterator[Document]:
    for text in texts:
        text = text.strip()
        if text:
            fingerprint = document_fingerprint(text)
            if fingerprint not in seen:
                seen.add(fingerprint)
                yield Document(fingerprint, text)


def _require_count(split: Split, documents: list[Document], requested: int) -> None:
    if len(documents) < requested:
        raise ValueError(
            f"Requested {requested} {split} documents, "
            f"but found only {len(documents)} eligible unique documents"
        )


def select_documents(
    training: Iterable[str], evaluation: Iterable[str], config: TinyStoriesConfig
) -> dict[Split, list[Document]]:
    """Assign evaluation identities before applying caps or taking training rows."""
    seen: set[bytes] = set()
    selected: dict[Split, list[Document]] = {split: [] for split in SPLITS}
    limits: dict[Split, int] = {
        "train": config.train_documents,
        "validation": config.validation_documents,
        "test": config.test_documents,
    }
    seed = config.split_seed.to_bytes(8, "big")
    for document in unique_documents(evaluation, seen):
        split: Split = (
            "test" if sha256(seed + document.fingerprint).digest()[0] < 128 else "validation"
        )
        if len(selected[split]) < limits[split]:
            selected[split].append(document)

    for split in ("validation", "test"):
        _require_count(split, selected[split], limits[split])
    selected["train"] = list(islice(unique_documents(training, seen), limits["train"]))
    _require_count("train", selected["train"], limits["train"])
    return selected
