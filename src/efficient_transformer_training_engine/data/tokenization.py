"""Byte-level BPE and explicit end-of-document markers."""

from collections.abc import Iterable, Iterator
from itertools import batched

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"
PAD_ID = 0
EOS_ID = 1


def train_tokenizer(training_texts: Iterable[str], vocab_size: int) -> Tokenizer:
    if vocab_size < 258:
        raise ValueError("BPE vocabulary must have room for 256 bytes and two special tokens")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[PAD_TOKEN, EOS_TOKEN],
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    tokenizer.train_from_iterator(training_texts, trainer=trainer)
    # Treat literal markers in text as bytes. The pipeline inserts EOS itself.
    tokenizer.encode_special_tokens = True
    return tokenizer


def encode_documents(tokenizer: Tokenizer, texts: Iterable[str]) -> Iterator[list[int]]:
    for batch in batched(texts, 64):
        for encoding in tokenizer.encode_batch(list(batch), add_special_tokens=False):
            yield [*encoding.ids, EOS_ID]
