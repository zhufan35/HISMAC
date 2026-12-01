#!/usr/bin/env python3
"""Run paired Full, Entropy, and Random-update training arms."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import train
from utils.config import deep_update, load_config, resolve_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "selective_updating.yaml")
    )
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_best(output_dir):
    frame = pd.read_csv(output_dir / "HISMAC_epoch_metrics.csv")
    best = frame.loc[frame["val_macro_f1"].idxmax()]
    total_batches = int((frame["num_batches_epoch"]).sum())
    actual_updates = int(best["num_updates_cumulative"])
    return {
        "best_epoch": int(best.epoch),
        "val_macro_f1_pct": 100.0 * float(best.val_macro_f1),
        "optimizer_steps": actual_updates,
        "update_ratio": actual_updates / float(total_batches),
    }


def main():
    args = parse_args()
    config = load_config(args.config)
    seeds = args.seed or [int(value) for value in config["experiment"]["seeds"]]
    data_path = resolve_path(
        config["dataset"].get(
            "processed_file", "data/processed/pamap2_hard_context_39.npz"
        )
    )
    entropy_gamma = float(config["selective_updating"]["gamma"])
    rows = []
    for seed in seeds:
        completed = {}
        for strategy in ("F", "E", "R"):
            run_config = deep_update(config, {})
            run_config["experiment"]["skip_test_evaluation"] = False
            if strategy == "F":
                run_config["training"]["update_policy"] = "full"
            elif strategy == "E":
                run_config["training"]["update_policy"] = "entropy"
                run_config["selective_updating"]["gamma"] = entropy_gamma
            else:
                if "E" not in completed and not args.dry_run:
                    raise RuntimeError("Random arm requires the paired entropy arm")
                run_config["training"]["update_policy"] = "random"
                if "E" in completed:
                    run_config["training"]["random_update_ratio"] = (
                        completed["E"]["update_ratio"]
                    )
            output_dir = (
                ROOT / "runs" / "selective" / strategy / ("seed_%d" % seed)
            )
            print("%s seed=%d -> %s" % (strategy, seed, output_dir))
            if not args.dry_run:
                train.run(
                    run_config,
                    seed,
                    data_path,
                    str(output_dir),
                    args.device,
                )
                completed[strategy] = read_best(output_dir)
                completed[strategy].update(
                    {
                        "strategy": strategy,
                        "seed": int(seed),
                        "checkpoint": str(output_dir / "best_model.pt"),
                    }
                )
                rows.append(dict(completed[strategy]))
    if args.dry_run:
        return
    out_dir = ROOT / "runs" / "selective"
    frame = pd.DataFrame(rows).sort_values(["seed", "strategy"])
    frame.to_csv(out_dir / "selective_update_summary.csv", index=False)
    with (out_dir / "protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "entropy_gamma": entropy_gamma,
                "random_ratio_source": "matched to each seed's entropy update ratio",
                "training": False if args.dry_run else True,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
