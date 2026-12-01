#!/usr/bin/env python3
"""Validation-only entropy-threshold sweep and lock protocol."""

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


def main():
    args = parse_args()
    config = load_config(args.config)
    seeds = args.seed or [int(value) for value in config["experiment"]["seeds"]]
    data_path = resolve_path(
        config["dataset"].get(
            "processed_file", "data/processed/pamap2_hard_context_39.npz"
        )
    )
    gammas = [
        float(value)
        for value in config["selective_updating"]["candidate_gammas"]
    ]
    rows = []
    for gamma in gammas:
        run_config = deep_update(
            config,
            {
                "experiment": {"skip_test_evaluation": True},
                "training": {"update_policy": "entropy"},
                "selective_updating": {"gamma": gamma},
            },
        )
        for seed in seeds:
            output_dir = (
                ROOT / "runs" / "entropy_sweep"
                / ("gamma_%0.2f" % gamma) / ("seed_%d" % int(seed))
            )
            print("gamma=%.2f seed=%d -> %s" % (gamma, seed, output_dir))
            if args.dry_run:
                continue
            train.run(
                run_config,
                seed,
                data_path,
                str(output_dir),
                args.device,
            )
            epoch_csv = output_dir / "HISMAC_epoch_metrics.csv"
            frame = pd.read_csv(epoch_csv)
            best = frame.loc[frame["val_macro_f1"].idxmax()]
            rows.append(
                {
                    "gamma": gamma,
                    "seed": int(seed),
                    "best_epoch": int(best.epoch),
                    "val_macro_f1_pct": 100.0 * float(best.val_macro_f1),
                    "optimizer_steps": int(best.num_updates_cumulative),
                    "update_ratio": float(best.num_updates_cumulative)
                    / float(best.num_batches_epoch * best.epoch),
                    "checkpoint": str(output_dir / "best_model.pt"),
                }
            )
    if args.dry_run:
        return
    results = pd.DataFrame(rows)
    out_dir = ROOT / "runs" / "entropy_sweep"
    results.to_csv(out_dir / "validation_per_run.csv", index=False)
    reference = results[results.gamma == 0.0].set_index("seed")[
        "val_macro_f1_pct"
    ]
    summary = []
    rule = config["selective_updating"]["selection"]
    for gamma, group in results.groupby("gamma"):
        group = group.copy()
        group["delta_pp"] = group.apply(
            lambda row: row.val_macro_f1_pct - reference.loc[row.seed], axis=1
        )
        summary.append(
            {
                "gamma": float(gamma),
                "n_seeds": int(len(group)),
                "val_macro_f1_mean_pct": float(group.val_macro_f1_pct.mean()),
                "delta_mean_pp": float(group.delta_pp.mean()),
                "worst_seed_delta_pp": float(group.delta_pp.min()),
                "mean_optimizer_steps": float(group.optimizer_steps.mean()),
                "mean_update_ratio": float(group.update_ratio.mean()),
                "eligible": bool(
                    group.delta_pp.mean() >= rule["mean_delta_min_pp"]
                    and group.delta_pp.min()
                    >= rule["worst_seed_delta_min_pp"]
                ),
            }
        )
    summary_frame = pd.DataFrame(summary).sort_values("gamma")
    eligible = summary_frame[summary_frame.eligible].copy()
    if eligible.empty:
        raise RuntimeError("No threshold satisfies the validation lock")
    selected = eligible.sort_values(
        ["mean_optimizer_steps", "val_macro_f1_mean_pct", "gamma"],
        ascending=[True, False, True],
    ).iloc[0]
    summary_frame["selected"] = summary_frame.gamma == selected.gamma
    summary_frame.to_csv(out_dir / "validation_by_threshold.csv", index=False)
    lock = {
        "selection_rule": rule,
        "selected_gamma": float(selected.gamma),
        "test_used_for_selection": False,
        "selected_row": {
            key: (bool(value) if isinstance(value, bool) else
                  (int(value) if key == "n_seeds" else float(value)))
            for key, value in selected.to_dict().items()
        },
    }
    with (out_dir / "selection_lock.json").open("w", encoding="utf-8") as handle:
        json.dump(lock, handle, indent=2)
    print("Locked gamma=%.2f" % float(selected.gamma))


if __name__ == "__main__":
    main()
