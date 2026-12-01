#!/usr/bin/env python3
"""Run the ten released S4 ablation configurations."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import train
from utils.config import deep_update, load_config, resolve_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "ablation.yaml"))
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    variants = config.pop("variants")
    selected = args.variant or list(variants)
    seeds = args.seed or [int(value) for value in config["experiment"]["seeds"]]
    data_path = resolve_path(
        config["dataset"].get(
            "processed_file", "data/processed/pamap2_hard_context_39.npz"
        )
    )
    for name in selected:
        if name not in variants:
            raise SystemExit("Unknown ablation variant: %s" % name)
        merged = deep_update(config, variants[name])
        for seed in seeds:
            output_dir = (
                ROOT / "runs" / "ablation" / name / ("seed_%d" % int(seed))
            )
            print("%s seed=%d -> %s" % (name, seed, output_dir))
            if not args.dry_run:
                train.run(
                    merged,
                    seed,
                    data_path,
                    str(output_dir),
                    args.device,
                )


if __name__ == "__main__":
    main()
