#!/usr/bin/env python3
"""Prepare the PAMAP2-Hard-Context dataset from the official raw files."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    dataset = config["dataset"]
    raw_root = args.raw_root or resolve_path(dataset["raw_root"])
    output_dir = args.output_dir or resolve_path(dataset["processed_dir"])
    seed = args.seed if args.seed is not None else int(
        dataset.get("preprocessing_seed", 42)
    )
    command = [
        sys.executable,
        str(ROOT / "data" / "prepare_pamap2.py"),
        "--pamap2_root", raw_root,
        "--out_dir", output_dir,
        "--out_name", "pamap2_hard_context_39",
        "--window_size", str(int(dataset["window_size"])),
        "--stride_train", str(int(dataset["stride_train"])),
        "--stride_eval", str(int(dataset["stride_eval"])),
        "--min_majority_ratio", str(float(dataset["min_majority_ratio"])),
        "--p_full", str(float(dataset["missing_sensor"]["p_full"])),
        "--p_drop_each", str(float(dataset["missing_sensor"]["p_drop_each"])),
        "--gaussian_noise_std", str(float(dataset["missing_sensor"]["gaussian_noise_std"])),
        "--seed", str(seed),
    ]
    if dataset.get("keep_heart_rate", False):
        command.append("--keep_heart_rate")
        command[command.index("pamap2_hard_context_39")] = "pamap2_hard_context_40_legacy"
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
