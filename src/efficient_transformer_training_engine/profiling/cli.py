"""Command handler for bounded training probes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..data import load_prepared_data
from ..training.cli import load_training_settings
from .benchmark import ProfileConfig, profile_training


def profile_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        config = ProfileConfig(warmup_steps=args.warmup_steps, measured_steps=args.steps)
        data = load_prepared_data(Path(args.data))
        model, training = load_training_settings(data, Path(args.config))
        trace_path = None if args.trace is None else Path(args.trace)
        result = profile_training(data, model, training, config, trace_path=trace_path)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(result), indent=2, allow_nan=False))
