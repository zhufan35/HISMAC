#!/usr/bin/env python3
"""Evaluate a locked HISMAC checkpoint."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import confusion_matrix, recognition_metrics
from training import runner
from utils.config import load_config, resolve_path, runner_argv


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate HISMAC.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main():
    parsed = parse_args()
    config = load_config(parsed.config)
    model_cfg = config["model"]
    data_path = parsed.data or config["dataset"].get(
        "processed_file", "data/processed/pamap2_hard_context_39.npz"
    )
    data_path = resolve_path(data_path)
    checkpoint = Path(parsed.checkpoint).expanduser().resolve()
    device_name = parsed.device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device_name)
    output_dir = Path(
        parsed.output_dir or (checkpoint.parent / ("evaluation_" + parsed.split))
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    argv = runner_argv(
        config=config,
        seed=int(config["experiment"]["seeds"][0]),
        data_path=data_path,
        output_dir=str(output_dir),
        device=device_name,
    )
    old_argv = sys.argv
    try:
        sys.argv = [str(ROOT / "training" / "runner.py")] + argv
        train_args = runner.parse_args()
    finally:
        sys.argv = old_argv

    info = runner.load_pamap2_dataset(data_path)
    model_module = runner.load_source_module(
        train_args.model_file, module_name="hismac_eval_model"
    )
    model = runner.build_hippo_model(
        model_module, info["input_dim"], info["num_classes"], train_args
    ).to(device)
    model.load_state_dict(torch.load(str(checkpoint), map_location=device))
    model.eval()

    dataset = info[parsed.split]
    loader = DataLoader(
        dataset,
        batch_size=parsed.batch_size,
        shuffle=False,
        num_workers=0,
    )
    pooled = runner.evaluate(
        model=model,
        loader=loader,
        device=device,
        num_classes=info["num_classes"],
        args=train_args,
        prefix=parsed.split,
    )

    all_true = []
    all_pred = []
    all_transition = []
    with torch.no_grad():
        for batch in loader:
            x, y, transition, _ = batch
            output = model(x.to(device))
            logits, target = runner.align_logits_and_targets(
                runner.extract_logits(output), y.to(device)
            )
            all_true.append(target.cpu().numpy())
            all_pred.append(logits.argmax(-1).cpu().numpy())
            all_transition.append(transition.numpy())
    y_true = np.concatenate(all_true).astype(np.int64)
    y_pred = np.concatenate(all_pred).astype(np.int64)
    transition = np.concatenate(all_transition).astype(np.int64)
    metrics, class_rows = recognition_metrics(
        y_true, y_pred, transition, info["num_classes"]
    )
    metrics.update(
        {
            "split": parsed.split,
            "checkpoint": str(checkpoint),
            "data": data_path,
            "model_file": train_args.model_file,
        }
    )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"metrics": metrics, "runner": pooled}, handle, indent=2)
    pd.DataFrame(
        [
            {
                **metrics,
                "activity_id": row["activity_id"],
                "support": row["support"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
            }
            for row in class_rows
        ]
    ).to_csv(output_dir / "per_class_metrics.csv", index=False)

    subject_key = "subject_" + parsed.split
    raw = info["raw"]
    subject_rows = []
    if subject_key in raw:
        subjects = np.asarray(raw[subject_key], dtype=np.int64)
        for subject in sorted(np.unique(subjects).tolist()):
            mask = subjects == subject
            subject_metrics, _ = recognition_metrics(
                y_true[mask],
                y_pred[mask],
                transition[mask],
                info["num_classes"],
            )
            subject_metrics["subject"] = int(subject)
            subject_rows.append(subject_metrics)
    pd.DataFrame(subject_rows).to_csv(
        output_dir / "subjectwise_metrics.csv", index=False
    )
    np.savetxt(
        output_dir / "confusion_matrix.csv",
        confusion_matrix(y_true, y_pred, info["num_classes"]),
        delimiter=",",
        fmt="%d",
    )
    np.savez_compressed(
        output_dir / "predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        transition=transition,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
