"""Build and reuse revisioned, atomically published token streams."""

import errno
import json
import unicodedata
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import batched, chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
from tokenizers import Tokenizer

from .corpus import (
    SPLITS,
    TINYSTORIES_REPO,
    Document,
    Split,
    TinyStoriesConfig,
    select_documents,
    stream_tinystories,
)
from .packing import TOKEN_DTYPE, PackedDataset
from .tokenization import EOS_ID, PAD_ID, encode_documents, train_tokenizer

CACHE_SCHEMA = 1


class SplitMetadata(TypedDict):
    documents: int
    document_sha256: str
    tokens: int
    token_sha256: str


class Manifest(TypedDict):
    identity: dict[str, object]
    vocab_size: int
    pad_id: int
    eos_id: int
    tokenizer_sha256: str
    splits: dict[Split, SplitMetadata]


@dataclass(frozen=True, slots=True)
class PreparedData:
    directory: Path
    manifest: Manifest

    def dataset(self, split: Split, context_length: int) -> PackedDataset:
        metadata = self.manifest["splits"][split]
        return PackedDataset(self.directory / f"{split}.bin", metadata["tokens"], context_length)

    def load_tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        tokenizer.encode_special_tokens = True
        return tokenizer


def _write_split(path: Path, docs: list[Document], tokenizer: Tokenizer) -> SplitMetadata:
    document_digest = sha256()
    for doc in docs:
        document_digest.update(doc.fingerprint)

    token_digest = sha256()
    count = 0
    with path.open("wb") as file:
        encoded = encode_documents(tokenizer, (doc.text for doc in docs))
        for batch in batched(encoded, 64):
            tokens = np.fromiter(chain.from_iterable(batch), dtype=TOKEN_DTYPE)
            payload = tokens.tobytes()
            file.write(payload)
            token_digest.update(payload)
            count += len(tokens)
    return {
        "documents": len(docs),
        "document_sha256": document_digest.hexdigest(),
        "tokens": count,
        "token_sha256": token_digest.hexdigest(),
    }


def _read_cache(directory: Path, identity: dict[str, object] | None = None) -> PreparedData:
    try:
        manifest: Manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        saved_identity = manifest["identity"]
        if identity is not None and saved_identity != identity:
            raise ValueError("cache identity mismatch")
        if saved_identity["schema"] != CACHE_SCHEMA or saved_identity["token_dtype"] != TOKEN_DTYPE.str:
            raise ValueError("unsupported cache format")
        tokenizer_hash = sha256((directory / "tokenizer.json").read_bytes()).hexdigest()
        if tokenizer_hash != manifest["tokenizer_sha256"]:
            raise ValueError("tokenizer checksum mismatch")
        for split in SPLITS:
            tokens = manifest["splits"][split]["tokens"]
            size = (directory / f"{split}.bin").stat().st_size
            if type(tokens) is not int or tokens < 2 or size != tokens * TOKEN_DTYPE.itemsize:
                raise ValueError(f"invalid {split} token file length")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Incomplete or invalid data cache at {directory}: {error}") from error
    return PreparedData(directory, manifest)


def load_prepared_data(directory: Path) -> PreparedData:
    """Open an existing cache by its prepared directory without contacting the Hub."""
    return _read_cache(directory.resolve())


def prepare_tinystories(config: TinyStoriesConfig, cache_dir: Path) -> PreparedData:
    """Cache train-only BPE and packed split streams. Existing hits work offline."""
    identity: dict[str, object] = {
        "schema": CACHE_SCHEMA,
        "source": TINYSTORIES_REPO,
        "config": asdict(config),
        "datasets_version": version("datasets"),
        "tokenizers_version": version("tokenizers"),
        "unicode_version": unicodedata.unidata_version,
        "token_dtype": TOKEN_DTYPE.str,
    }
    key = sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    cache_dir = cache_dir.resolve()
    directory = cache_dir / key
    if directory.exists():
        return _read_cache(directory, identity)

    cache_dir.mkdir(parents=True, exist_ok=True)
    docs = select_documents(
        stream_tinystories(config.revision, "train"),
        stream_tinystories(config.revision, "validation"),
        config,
    )
    tokenizer = train_tokenizer((doc.text for doc in docs["train"]), config.vocab_size)
    with TemporaryDirectory(prefix=".prepare-", dir=cache_dir) as temporary:
        staging = Path(temporary)
        tokenizer_path = staging / "tokenizer.json"
        tokenizer.save(str(tokenizer_path))
        manifest: Manifest = {
            "identity": identity,
            "vocab_size": tokenizer.get_vocab_size(),
            "pad_id": PAD_ID,
            "eos_id": EOS_ID,
            "tokenizer_sha256": sha256(tokenizer_path.read_bytes()).hexdigest(),
            "splits": {
                split: _write_split(staging / f"{split}.bin", docs[split], tokenizer)
                for split in SPLITS
            },
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        try:
            staging.rename(directory)
        except OSError as error:
            # Another process can publish the same cache while this one is building it.
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not directory.is_dir():
                raise

    return _read_cache(directory, identity)
