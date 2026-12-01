#!/usr/bin/env python3
"""Compute the released DG/EC representation geometry analysis.

This script is inference-only. Full and rate-only checkpoints are interpreted
according to their actual trained DG readout; they are not one another's
counterfactual.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import runner
from utils.config import load_config, resolve_path, runner_argv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "main_experiment.yaml")
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arm", choices=["full", "rate_only"], default="full")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-seed", type=int, default=20261026)
    parser.add_argument("--max-per-class", type=int, default=120)
    return parser.parse_args()


def parse_model_args(config, data_path, output_dir, device):
    argv = runner_argv(
        config,
        seed=int(config["experiment"]["seeds"][0]),
        data_path=data_path,
        output_dir=output_dir,
        device=device,
    )
    old_argv = sys.argv
    try:
        sys.argv = [str(ROOT / "training" / "runner.py")] + argv
        return runner.parse_args()
    finally:
        sys.argv = old_argv


def pair_values(features, labels):
    normalized = features / (
        np.linalg.norm(features, axis=1, keepdims=True) + 1e-12
    )
    similarity = normalized @ normalized.T
    upper = np.triu_indices(len(labels), 1)
    same = labels[:, None] == labels[None, :]
    return similarity[upper], same[upper]


def main():
    parsed = parse_args()
    config = load_config(parsed.config)
    data_path = resolve_path(
        parsed.data or config["dataset"].get(
            "processed_file", "data/processed/pamap2_hard_context_39.npz"
        )
    )
    output_dir = Path(parsed.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_args = parse_model_args(
        config, data_path, str(output_dir), parsed.device
    )
    if parsed.arm == "rate_only":
        model_args.model_file = str(
            ROOT / "models" / "variants" / "rate_only.py"
        )
        branch_name = "projected_rate"
    else:
        branch_name = "membrane_projection"
    info = runner.load_pamap2_dataset(data_path)
    module = runner.load_source_module(
        model_args.model_file, module_name="dg_geometry_model"
    )
    device = torch.device(parsed.device)
    model = runner.build_hippo_model(
        module, info["input_dim"], info["num_classes"], model_args
    ).to(device)
    model.load_state_dict(
        torch.load(parsed.checkpoint, map_location=device)
    )
    model.eval()
    model.dg.cfg = dataclasses.replace(
        model.dg.cfg, dg_return_diagnostics=True
    )

    y_val = info["raw"]["y_val"].astype(np.int64)
    rng = np.random.default_rng(parsed.sample_seed)
    indices = []
    for label in sorted(np.unique(y_val).tolist()):
        candidates = np.flatnonzero(y_val == label)
        take = min(parsed.max_per_class, len(candidates))
        indices.extend(
            rng.choice(candidates, size=take, replace=False).tolist()
        )
    indices = np.asarray(sorted(indices), dtype=np.int64)
    subset = Subset(info["val"], indices.tolist())
    loader = DataLoader(subset, batch_size=64, shuffle=False, num_workers=0)
    values = {
        name: []
        for name in (
            "ec", "spike_rate", "rate_counts",
            "branch_input", "branch_proj", "fused",
        )
    }
    labels = []
    mem_proj = model.dg.mem_proj
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1]
            output = model(x)
            values["ec"].append(output["ec"].mean(1).cpu().numpy())
            values["spike_rate"].append(output["spikes"].mean(1).cpu().numpy())
            rate_counts = output["spike_counts"].mean(1)
            values["rate_counts"].append(rate_counts.cpu().numpy())
            branch_input = (
                output["membrane"].mean(1)
                if branch_name == "membrane_projection"
                else rate_counts
            )
            values["branch_input"].append(branch_input.cpu().numpy())
            values["branch_proj"].append(mem_proj(branch_input).cpu().numpy())
            values["fused"].append(output["dg_features"].mean(1).cpu().numpy())
            labels.append(y.numpy())
    features = {
        key: np.concatenate(items) for key, items in values.items()
    }
    labels = np.concatenate(labels)
    np.savez_compressed(
        output_dir / "features.npz", y=labels, idx=indices, **features
    )
    ec_values, same = pair_values(features["ec"], labels)
    high_threshold = float(np.quantile(ec_values[~same], 0.9))
    high_mask = (~same) & (ec_values >= high_threshold)
    rows = []
    for name, feature in features.items():
        cosines, _ = pair_values(feature, labels)
        rows.append(
            {
                "arm": parsed.arm,
                "branch_name": branch_name,
                "feature": name,
                "dim": int(feature.shape[1]),
                "n_windows": int(len(labels)),
                "n_pairs": int(len(same)),
                "same_cos": float(cosines[same].mean()),
                "different_cos": float(cosines[~same].mean()),
                "gap": float(cosines[same].mean() - cosines[~same].mean()),
                "high_ec_similarity_different_label_cos": float(
                    cosines[high_mask].mean()
                ),
                "sample_seed": parsed.sample_seed,
                "max_per_class": parsed.max_per_class,
                "checkpoint": str(Path(parsed.checkpoint).resolve()),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "geometry.csv", index=False)
    with (output_dir / "sampling.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "sample_seed": parsed.sample_seed,
                "max_per_class": parsed.max_per_class,
                "n_windows": int(len(labels)),
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
