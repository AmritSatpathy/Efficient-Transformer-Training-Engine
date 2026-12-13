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
    profile = commands.add_parser("profile", help="measure a bounded sequence of training updates")
    profile.add_argument("--data", required=True, help="prepared cache directory")
    profile.add_argument("--config", required=True, help="TOML model and training configuration")
    profile.add_argument("--warmup-steps", type=int, default=2)
    profile.add_argument("--steps", type=int, default=3, help="measured training updates")
    profile.add_argument("--trace", help="optional new path for the separate Chrome trace")
    profile.set_defaults(handler=_profile)
    study = commands.add_parser("study", help="screen and train a matrix under one budget protocol")
    study.add_argument("--data", required=True, help="prepared cache directory")
    study.add_argument("--config", required=True, help="TOML candidate matrix and budget configuration")
    study.add_argument("--budget", help="optional TOML file replacing the matrix's [budget] table")
    study.add_argument("--run-dir", required=True, help="new or existing directory for this study")
    study.set_defaults(handler=_study)
    report = commands.add_parser("report", help="plot and summarize one completed study")
    report.add_argument("--study", required=True, help="directory containing a study plan and summary")
    report.add_argument("--output", required=True, help="new directory for the report and figures")
    report.add_argument("--reference", help="name of the reference candidate for paired ablations")
    report.set_defaults(handler=_report)
    finalize = commands.add_parser("finalize", help="score a predeclared study winner on held-out data")
    finalize.add_argument("--study", required=True, help="directory for a completed final study")
    finalize.add_argument("--data", required=True, help="prepared cache from the study")
    finalize.set_defaults(handler=_finalize)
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


def _profile(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .profiling.cli import profile_command

    profile_command(parser, args)


def _study(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .experiments.cli import study_command

    study_command(parser, args)


def _report(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .experiments.cli import report_command

    report_command(parser, args)


def _finalize(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .experiments.cli import finalize_command

    finalize_command(parser, args)


def _generate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .training.cli import generate_command

    generate_command(parser, args)
