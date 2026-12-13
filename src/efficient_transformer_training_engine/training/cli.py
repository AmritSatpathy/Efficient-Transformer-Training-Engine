"""Training and generation command handlers."""

import argparse
import json
import tomllib
from pathlib import Path

from ..data import PreparedData, load_prepared_data
from ..model import DecoderConfig
from .checkpoint import load_decoder
from .config import TrainingConfig
from .engine import train
from .generation import GenerationConfig, generate_tokens


def load_training_settings(
    data: PreparedData, config_path: Path
) -> tuple[DecoderConfig, TrainingConfig]:
    with config_path.open("rb") as file:
        settings = tomllib.load(file)
    if settings.keys() != {"model", "training"}:
        raise ValueError("config must contain [model] and [training] tables")
    model_settings = {"vocab_size": data.manifest["vocab_size"], **settings["model"]}
    return DecoderConfig(**model_settings), TrainingConfig(**settings["training"])


def train_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        data = load_prepared_data(Path(args.data))
        model, config = load_training_settings(data, Path(args.config))
        result = train(
            data, model, config, Path(args.run_dir),
            resume=args.resume, pause_after_step=args.pause_after_step,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "reason": result.reason,
        "steps": result.state.step,
        "skipped_updates": result.state.skipped_updates,
        "train_tokens": result.state.train_tokens,
        "effective_precision": result.effective_precision,
        "precision_fallback_reason": result.precision_fallback_reason,
        "checkpoint": str(result.checkpoint),
        "best_checkpoint": str(result.best_checkpoint) if result.best_checkpoint else None,
        "best_validation_cross_entropy": result.state.best_val_loss,
    }, indent=2, allow_nan=False))


def generate_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        data = load_prepared_data(Path(args.data))
        model = load_decoder(Path(args.checkpoint), data, device=args.device)
        tokenizer = data.load_tokenizer()
        config = GenerationConfig(
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, seed=args.seed,
        )
        prompt = tokenizer.encode(args.prompt, add_special_tokens=False).ids
        tokens = generate_tokens(
            model, prompt, config, eos_id=data.manifest["eos_id"], pad_id=data.manifest["pad_id"],
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "prompt": args.prompt,
        "completion": tokenizer.decode(tokens),
        "token_ids": tokens,
    }, indent=2, ensure_ascii=False))
