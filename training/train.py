#!/usr/bin/env python3
"""Train HISMAC from a YAML configuration."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import runner
from utils.config import load_config, resolve_path, runner_argv


def parse_args():
    parser = argparse.ArgumentParser(description="Train HISMAC on PAMAP2.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    args, runner_args = parser.parse_known_args()
    args.runner_args = runner_args
    return args


def run(config, seed, data_path, output_dir, device, extra_args=None):
    argv = runner_argv(
        config=config,
        seed=int(seed),
        data_path=data_path,
        output_dir=output_dir,
        device=device,
        extra_args=extra_args,
    )
    old_argv = sys.argv
    try:
        sys.argv = [str(ROOT / "training" / "runner.py")] + argv
        runner.main()
    finally:
        sys.argv = old_argv


def main():
    args = parse_args()
    config = load_config(args.config)
    seed = args.seed
    if seed is None:
        seed = int(config["experiment"]["seeds"][0])
    data_path = args.data or config["dataset"].get(
        "processed_file", "data/processed/pamap2_hard_context_39.npz"
    )
    data_path = resolve_path(data_path)
    if not Path(data_path).is_file():
        raise FileNotFoundError(
            "Processed dataset not found: %s\n"
            "Run scripts/prepare_data.py first." % data_path
        )
    output_dir = args.output_dir or str(
        ROOT / "runs" / "main" / ("seed_%d" % seed)
    )
    device = args.device or (
        "cuda" if __import__("torch").cuda.is_available() else "cpu"
    )
    run(
        config,
        seed,
        data_path,
        output_dir,
        device,
        extra_args=args.runner_args,
    )


if __name__ == "__main__":
    main()
