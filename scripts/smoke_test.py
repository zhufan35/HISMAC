#!/usr/bin/env python3
"""Release smoke checks for model, loss, data, and ablation construction."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import runner, train
from utils.config import deep_update, load_config, resolve_path, runner_argv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-runner-step", action="store_true")
    return parser.parse_args()


def args_for(config, seed, data_path, output_dir, device):
    argv = runner_argv(
        config,
        seed=seed,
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


def main():
    parsed = parse_args()
    config = load_config(str(ROOT / "configs" / "main_experiment.yaml"))
    ablation = load_config(str(ROOT / "configs" / "ablation.yaml"))
    variants = ablation.pop("variants")
    device = torch.device(parsed.device)

    # Check the exact paper input interface: 1 x 39 x 512.
    full_cfg = deep_update(config, {})
    full_args = args_for(full_cfg, 456, "unused.npz", "unused", "cpu")
    full_module = runner.load_source_module(
        full_args.model_file, module_name="smoke_full_model"
    )
    full_model = runner.build_hippo_model(full_module, 39, 12, full_args).to(device)
    full_model.train()
    x = torch.randn(1, 512, 39, device=device)
    y = torch.tensor([3], dtype=torch.long, device=device)
    mode = torch.tensor([1], dtype=torch.long, device=device)
    output = full_model(x)
    losses = full_model.compute_loss(output, y, mode_targets=mode)
    assert tuple(output["logits"].shape)[-1] == 12
    losses["loss"].backward()
    optimizer = torch.optim.AdamW(full_model.parameters(), lr=1e-3)
    optimizer.step()
    print("PASS full model forward/loss/backward/optimizer")

    # Check all released S4 model variants and their CA1 modes.
    for name, override in variants.items():
        merged = deep_update(full_cfg, override)
        model_args = args_for(merged, 456, "unused.npz", "unused", "cpu")
        module = runner.load_source_module(
            model_args.model_file, module_name="smoke_" + name
        )
        model = runner.build_hippo_model(module, 39, 12, model_args).to(device)
        model.eval()
        with torch.no_grad():
            result = model(x)
        assert tuple(result["logits"].shape)[-1] == 12
        print("PASS variant", name)

    # Check entropy gate's actual true/false decision.
    no_gate = deep_update(
        full_cfg,
        {"training": {"update_policy": "full"}},
    )
    no_gate_args = args_for(no_gate, 456, "unused.npz", "unused", "cpu")
    no_gate_args.gate_mode = "none"
    no_gate_model = runner.build_hippo_model(
        runner.load_source_module(
            no_gate_args.model_file, module_name="smoke_gate_none"
        ),
        39,
        12,
        no_gate_args,
    ).to(device).eval()
    with torch.no_grad():
        assert bool(no_gate_model(x)["should_update"].item()) is True
    gate_args = args_for(full_cfg, 456, "unused.npz", "unused", "cpu")
    gate_args.gate_mode = "hard"
    gate_args.entropy_threshold = 1e6
    gate_model = runner.build_hippo_model(
        runner.load_source_module(
            gate_args.model_file, module_name="smoke_gate_high"
        ),
        39,
        12,
        gate_args,
    ).to(device).eval()
    with torch.no_grad():
        assert bool(gate_model(x)["should_update"].item()) is False
    print("PASS entropy gate true/false decisions")

    if parsed.skip_runner_step:
        return

    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        synthetic = tmp / "synthetic.npz"
        command = [
            sys.executable,
            str(ROOT / "scripts" / "make_synthetic_data.py"),
            "--output", str(synthetic),
            "--seq-len", "64",
            "--channels", "39",
        ]
        import subprocess

        subprocess.run(command, check=True)
        train.run(
            full_cfg,
            456,
            str(synthetic),
            str(tmp / "run"),
            parsed.device,
            extra_args=["--smoke-test", "--smoke-batches", "1"],
        )
        assert (tmp / "run" / "best_model.pt").is_file()
        import pandas as pd

        full_epoch = pd.read_csv(tmp / "run" / "HISMAC_epoch_metrics.csv")
        assert int(full_epoch["num_updates_epoch"].iloc[0]) == 1
        assert int(full_epoch["backward_calls_epoch"].iloc[0]) == 1
        print("PASS data interface and one-step end-to-end runner")

        skip_cfg = deep_update(
            full_cfg,
            {
                "experiment": {"skip_test_evaluation": True},
                "training": {
                    "update_policy": "random",
                    "random_update_ratio": 0.0,
                },
            },
        )
        train.run(
            skip_cfg,
            456,
            str(synthetic),
            str(tmp / "skip_run"),
            parsed.device,
            extra_args=["--smoke-test", "--smoke-batches", "1"],
        )
        skip_epoch = pd.read_csv(
            tmp / "skip_run" / "HISMAC_epoch_metrics.csv"
        )
        assert int(skip_epoch["num_updates_epoch"].iloc[0]) == 0
        assert int(skip_epoch["backward_calls_epoch"].iloc[0]) == 0
        print("PASS skipped-update path performs zero backward and optimizer steps")


if __name__ == "__main__":
    main()
