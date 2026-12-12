"""Efficient Transformer Training Engine command line entry point."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="efficient-transformer-training-engine")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-data", help="prepare a pinned TinyStories subset")
    prepare.add_argument("--cache-dir", default="artifacts/data")
    prepare.add_argument("--train-documents", type=int, default=1000)
    prepare.add_argument("--validation-documents", type=int, default=100)
    prepare.add_argument("--test-documents", type=int, default=100)
    prepare.add_argument("--vocab-size", type=int, default=8192)
    prepare.add_argument("--split-seed", type=int, default=42)
    prepare.add_argument("--revision", help="full Hugging Face commit SHA")
    prepare.set_defaults(handler=_prepare_data)
    train = commands.add_parser("train", help="train the baseline on a prepared dataset")
    train.add_argument("--data", required=True, help="prepared cache directory")
    train.add_argument("--config", required=True, help="TOML model and training configuration")
    train.add_argument("--run-dir", required=True, help="directory for metrics and checkpoints")
    train.add_argument("--resume", action="store_true", help="resume from the run's last.pt")
    train.add_argument("--pause-after-step", type=int, help="pause after this update attempt")
    train.set_defaults(handler=_train)
    generate = commands.add_parser("generate", help="generate text from a decoder checkpoint")
    generate.add_argument("--data", required=True, help="prepared cache directory for the tokenizer")
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--prompt", default="")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--top-k", type=int)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--device", default="cpu")
    generate.set_defaults(handler=_generate)
    args = parser.parse_args()
    args.handler(parser, args)


def _prepare_data(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    import json
    from pathlib import Path

    from .data import TINYSTORIES_REVISION, TinyStoriesConfig, prepare_tinystories

    try:
        config = TinyStoriesConfig(
            train_documents=args.train_documents,
            validation_documents=args.validation_documents,
            test_documents=args.test_documents,
            vocab_size=args.vocab_size,
            split_seed=args.split_seed,
            revision=TINYSTORIES_REVISION if args.revision is None else args.revision,
        )
        data = prepare_tinystories(config, Path(args.cache_dir))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"directory": str(data.directory), **data.manifest}, indent=2, sort_keys=True))


def _train(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .training.cli import train_command

    train_command(parser, args)


def _generate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .training.cli import generate_command

    generate_command(parser, args)
