#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Standalone metrics runner for full HippoSNNModel on PAMAP2-Hard-Context.

Expected model file:
    HippoModel_patched.py

Expected unified PAMAP2 dataset keys:
    X_train, y_train, transition_train
    X_test, y_test, transition_test

Optional:
    X_val, y_val, transition_val
    current_label_train, current_label_test

Main metrics:
    train_acc
    test_acc
    test_macro_f1
    test_transition_acc
    test_non_transition_acc
    test_current_label_baseline_acc
    train/test entropy
    train/test spike_rate
    train/test time
    train/test energy
    CSV + summary CSV
"""

import copy
import argparse
import csv
import importlib.util
import math
import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import pynvml
    HAS_NVML = True
except Exception:
    pynvml = None
    HAS_NVML = False


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def safe_div(a: float, b: float) -> float:
    try:
        b = float(b)
        if b == 0.0 or math.isnan(b):
            return float("nan")
        return float(a) / b
    except Exception:
        return float("nan")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def count_trainable_params(model: nn.Module) -> int:
    return int(
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )


def count_total_params(model: nn.Module) -> int:
    return int(
        sum(
            p.numel()
            for p in model.parameters()
        )
    )


def macro_f1_numpy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> float:
    if y_true.size == 0:
        return float("nan")

    vals = []

    for c in range(int(num_classes)):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)

        if precision + recall == 0 or math.isnan(precision + recall):
            vals.append(0.0)
        else:
            vals.append(
                2.0 * precision * recall / (precision + recall)
            )

    return float(np.mean(vals))


def prediction_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    return -(
        probs * torch.log(probs + 1e-8)
    ).sum(dim=-1).mean()


def extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, dict):
        return out["logits"]

    if isinstance(out, tuple):
        return out[0]

    return out


def extract_spike_rate(out: Any) -> float:
    if isinstance(out, dict):
        for key in [
            "spike_rate",
            "SpikeRate",
            "firing_rate",
        ]:
            if key in out:
                value = out[key]
                try:
                    if torch.is_tensor(value):
                        return float(
                            value.detach().mean().cpu()
                        )
                    return float(value)
                except Exception:
                    pass

    return 0.0


def align_logits_and_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    PAMAP2 sequence classification:
        targets: [B]
        logits:  [B, T, C]
    Use final timestep logits.
    """
    if targets.dim() == 1:
        if logits.dim() == 3:
            logits = logits[:, -1, :]
        return logits, targets

    if targets.dim() == 2:
        if logits.dim() == 2:
            raise ValueError(
                "Sequence target needs sequence logits, got {}".format(
                    tuple(logits.shape)
                )
            )
        return logits[:, :targets.size(1), :], targets

    raise ValueError(
        "Unsupported target shape {}".format(tuple(targets.shape))
    )


# ============================================================
# Energy meter
# ============================================================

class EnergyMeter:
    def __init__(
        self,
        device: torch.device,
        interval: float = 0.05,
        enabled: bool = True,
    ):
        self.device = device
        self.interval = float(interval)

        self.enabled = (
            bool(enabled)
            and device.type == "cuda"
            and HAS_NVML
        )

        self.handle = None
        self.samples: List[Tuple[float, float]] = []
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()

        if self.enabled:
            try:
                pynvml.nvmlInit()

                idx = (
                    torch.cuda.current_device()
                    if device.index is None
                    else int(device.index)
                )

                self.handle = pynvml.nvmlDeviceGetHandleByIndex(idx)

            except Exception:
                self.enabled = False
                self.handle = None

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                now = time.time()
                power_w = (
                    float(
                        pynvml.nvmlDeviceGetPowerUsage(self.handle)
                    )
                    / 1000.0
                )
                self.samples.append((now, power_w))
            except Exception:
                pass

            self.stop_event.wait(self.interval)

    def start(self) -> None:
        if not self.enabled:
            return

        self.samples = []
        self.stop_event.clear()

        self.thread = threading.Thread(target=self._loop)
        self.thread.daemon = True
        self.thread.start()

    def stop(self) -> Dict[str, float]:
        if not self.enabled:
            return {
                "energy_j": float("nan"),
                "avg_power_w": float("nan"),
                "max_power_w": float("nan"),
                "num_power_samples": 0,
            }

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(
                timeout=max(1.0, 4.0 * self.interval)
            )

        if len(self.samples) < 2:
            return {
                "energy_j": float("nan"),
                "avg_power_w": float("nan"),
                "max_power_w": float("nan"),
                "num_power_samples": len(self.samples),
            }

        energy_j = 0.0
        powers = []

        for i in range(1, len(self.samples)):
            t0, p0 = self.samples[i - 1]
            t1, p1 = self.samples[i]

            dt = max(0.0, t1 - t0)
            energy_j += 0.5 * (p0 + p1) * dt
            powers.append(p0)

        powers.append(self.samples[-1][1])

        return {
            "energy_j": float(energy_j),
            "avg_power_w": float(np.mean(powers)),
            "max_power_w": float(np.max(powers)),
            "num_power_samples": len(self.samples),
        }


# ============================================================
# Dataset
# ============================================================

class PAMAP2HippoDataset(Dataset):
    def __init__(
        self,
        X,
        y,
        transition,
        current_label=None,
    ):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.transition = torch.as_tensor(transition, dtype=torch.long)

        if current_label is None:
            self.current_label = None
        else:
            self.current_label = torch.as_tensor(
                current_label,
                dtype=torch.long,
            )

    def __len__(self) -> int:
        return int(len(self.X))

    def __getitem__(self, idx: int):
        if self.current_label is None:
            current = torch.tensor(-1, dtype=torch.long)
        else:
            current = self.current_label[idx]

        return (
            self.X[idx],
            self.y[idx],
            self.transition[idx],
            current,
        )


def load_unified_pamap2_file(path: str) -> Dict[str, Any]:
    if path.endswith(".pt") or path.endswith(".pth"):
        return torch.load(path, map_location="cpu")

    if path.endswith(".npz"):
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}

    raise ValueError(f"Unsupported PAMAP2 dataset format: {path}")


def max_label_value(x) -> int:
    if isinstance(x, torch.Tensor):
        return int(x.max().item())
    return int(np.max(x))

def has_key(data: Dict[str, Any], key: str) -> bool:
    return key in data


def load_pamap2_dataset(path: str) -> Dict[str, Any]:
    data = load_unified_pamap2_file(path)

    required_keys = [
        "X_train", "y_train", "transition_train",
        "X_val", "y_val", "transition_val",
        "X_test", "y_test", "transition_test",
    ]

    missing = [k for k in required_keys if k not in data]
    if missing:
        raise KeyError(
            "PAMAP2 dataset is missing validation/test/train keys: "
            + ", ".join(missing)
            + ". Please regenerate the dataset with fixed train/val/test subject splits."
        )

    train_cur = (
        data["current_label_train"]
        if has_key(data, "current_label_train")
        else None
    )

    val_cur = (
        data["current_label_val"]
        if has_key(data, "current_label_val")
        else None
    )

    test_cur = (
        data["current_label_test"]
        if has_key(data, "current_label_test")
        else None
    )

    train = PAMAP2HippoDataset(
        data["X_train"],
        data["y_train"],
        data["transition_train"],
        train_cur,
    )

    val = PAMAP2HippoDataset(
        data["X_val"],
        data["y_val"],
        data["transition_val"],
        val_cur,
    )

    test = PAMAP2HippoDataset(
        data["X_test"],
        data["y_test"],
        data["transition_test"],
        test_cur,
    )

    num_classes = int(
        max(
            max_label_value(data["y_train"]),
            max_label_value(data["y_val"]),
            max_label_value(data["y_test"]),
        )
        + 1
    )

    input_dim = int(data["X_train"].shape[-1])
    seq_len = int(data["X_train"].shape[1])

    return {
        "train": train,
        "val": val,
        "test": test,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "seq_len": seq_len,
        "has_current_label": test_cur is not None,
        "raw": data,
    }

# ============================================================
# Dynamic model loading
# ============================================================

def load_source_module(
    path: str,
    module_name: str = "hippo_model_module",
):
    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)

    return mod


def build_hippo_model(
    mod: Any,
    input_dim: int,
    num_classes: int,
    args: argparse.Namespace,
) -> nn.Module:
    config_kwargs = dict(
        input_dim=input_dim,
        num_classes=num_classes,
        mode_dim=args.mode_dim,

        # EC
        ec_dim=args.ec_dim,
        ec_dropout=args.dropout,

        # DG / SNN
        dg_neurons=args.dg_neurons,
        dg_tau=args.dg_tau,
        dg_dt=args.dg_dt,
        dg_v_th=args.dg_v_th,
        dg_adaptive_threshold=not args.no_adaptive_threshold,
        dg_threshold_beta=args.dg_threshold_beta,
        dg_threshold_decay=args.dg_threshold_decay,
        dg_refractory_steps=args.dg_refractory_steps,
        spike_count_window=args.spike_count_window,
        dg_use_membrane_trace=not args.no_membrane_trace,
        dg_layernorm=not args.no_dg_layernorm,

        # Residuals
        ec_to_ca3_dim=args.ec_to_ca3_dim,
        ec_to_ca1_dim=args.ec_to_ca1_dim,

        # CA3
        ca3_type=args.ca3_type,
        ca3_hidden=args.ca3_hidden,
        ca3_layers=args.ca3_layers,
        ca3_dropout=args.dropout,

        # CA1
        ca1_hidden=args.ca1_hidden,
        ca1_layers=args.ca1_layers,
        ca1_dropout=args.dropout,
        use_ca1_correction=not args.no_ca1_correction,

        # Gate
        entropy_threshold=args.entropy_threshold,
        gate_mode=args.gate_mode,

        # Loss weights
        aux_mode_weight=args.aux_mode_weight,
        spike_sparsity_weight=args.spike_sparsity_weight,
        ca1_signal_sparsity_weight=args.ca1_signal_sparsity_weight,
    )
    if "ca1_ablation_mode" in getattr(
        mod.HippoConfig, "__dataclass_fields__", {}
    ):
        config_kwargs["ca1_ablation_mode"] = args.ca1_ablation_mode
    cfg = mod.HippoConfig(**config_kwargs)

    return mod.HippoSNNModel(cfg)


# ============================================================
# Cost proxy
# ============================================================

def estimate_hippo_forward_cost_per_sample(
    seq_len: int,
    input_dim: int,
    num_classes: int,
    args: argparse.Namespace,
) -> Tuple[float, str]:
    """
    Rough proxy only. This is not exact FLOPs.

    It accounts for:
    - EC linear
    - DG input current projection
    - GRU-like CA3
    - CA1 MLP/head
    """
    ec_dim = args.ec_dim
    dg_n = args.dg_neurons

    dg_out = dg_n * (1 if args.no_membrane_trace else 2)
    ca3_in = dg_out + args.ec_to_ca3_dim
    h = args.ca3_hidden
    ca1_in = h + args.ec_to_ca1_dim
    ca1_h = args.ca1_hidden

    ec_cost = 2.0 * seq_len * input_dim * ec_dim
    dg_cost = 2.0 * seq_len * ec_dim * dg_n

    ca3_cost = (
        2.0
        * seq_len
        * args.ca3_layers
        * 3.0
        * (ca3_in * h + h * h)
    )

    ca1_layers_cost = ca1_in * ca1_h

    if args.ca1_layers > 1:
        ca1_layers_cost += (
            args.ca1_layers - 1
        ) * ca1_h * ca1_h

    # base head + delta head + signal + mode head
    ca1_heads_cost = (
        ca1_h * num_classes
        + ca1_h * num_classes
        + ca1_h * 1
        + ca1_h * args.mode_dim
    )

    ca1_cost = 2.0 * seq_len * (
        ca1_layers_cost + ca1_heads_cost
    )

    value = ec_cost + dg_cost + ca3_cost + ca1_cost

    return float(value), "hippo_snn_gru_forward_proxy"


# ============================================================
# Training / evaluation
# ============================================================

@dataclass
class RunningCost:
    train_time_cum: float = 0.0
    train_energy_cum: float = 0.0
    updates_cum: int = 0
    c_train_cum: float = 0.0


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    model.train()
    synchronize(device)

    meter = EnergyMeter(
        device,
        interval=args.energy_interval,
        enabled=not args.no_measure_energy,
    )

    start = time.time()
    meter.start()

    loss_sum = 0.0
    main_loss_sum = 0.0
    aux_loss_sum = 0.0
    spike_sparse_sum = 0.0
    ca1_sparse_sum = 0.0

    entropy_sum = 0.0
    spike_sum = 0.0

    correct = 0
    total = 0

    trans_correct = 0
    trans_total = 0
    nontrans_correct = 0
    nontrans_total = 0

    batches = 0
    updates = 0
    backward_calls = 0
    samples = 0

    for batch_idx, batch in enumerate(loader, start=1):
        if args.max_train_batches and batch_idx > args.max_train_batches:
            break

        x, y, transition, current_label = batch

        x = x.to(device)
        y = y.to(device)
        transition = transition.to(device)

        # out = model(x)
        out = model(x)

        losses = model.compute_loss(
            out,
            targets=y,
            mode_targets=transition,
        )

        loss = losses["loss"]

        if args.update_policy == "full":
            should_update_bool = True
        elif args.update_policy == "random":
            should_update_bool = (
                args._update_rng.random() < args.random_update_ratio
            )
        else:
            should_update = out.get(
                "should_update",
                torch.tensor(True, device=device),
            )
            if torch.is_tensor(should_update):
                should_update_bool = bool(
                    should_update.detach().float().mean().item() > 0.5
                )
            else:
                should_update_bool = bool(should_update)

        optimizer.zero_grad(set_to_none=True)

        if should_update_bool:
            updates += 1
            backward_calls += 1
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )

            optimizer.step()
        else:
            # Model detail retained from the formal implementation.
            pass
        # losses = model.compute_loss(
        #     out,
        #     targets=y,
        #     mode_targets=transition,
        # )

        # loss = losses["loss"]

        # optimizer.zero_grad(set_to_none=True)
        # loss.backward()

        # if args.grad_clip > 0:
        #     torch.nn.utils.clip_grad_norm_(
        #         model.parameters(),
        #         args.grad_clip,
        #     )

        # optimizer.step()

        with torch.no_grad():
            logits, target = align_logits_and_targets(
                extract_logits(out),
                y,
            )

            pred = logits.argmax(dim=-1)

            correct += int((pred == target).sum().item())
            total += int(target.numel())

            mask = transition.bool()

            if mask.any():
                trans_correct += int(
                    (pred[mask] == target[mask]).sum().item()
                )
                trans_total += int(mask.sum().item())

            non_mask = ~mask

            if non_mask.any():
                nontrans_correct += int(
                    (pred[non_mask] == target[non_mask]).sum().item()
                )
                nontrans_total += int(non_mask.sum().item())

            loss_sum += float(loss.detach().item())
            main_loss_sum += float(
                losses.get(
                    "main_loss",
                    torch.zeros((), device=device),
                ).detach().item()
            )
            aux_loss_sum += float(
                losses.get(
                    "aux_mode_loss",
                    torch.zeros((), device=device),
                ).detach().item()
            )
            spike_sparse_sum += float(
                losses.get(
                    "spike_sparsity_loss",
                    torch.zeros((), device=device),
                ).detach().item()
            )
            ca1_sparse_sum += float(
                losses.get(
                    "ca1_signal_sparsity_loss",
                    torch.zeros((), device=device),
                ).detach().item()
            )

            entropy_sum += float(prediction_entropy(logits).item())
            spike_sum += extract_spike_rate(out)

            batches += 1
            samples += int(y.shape[0])

    synchronize(device)

    energy = meter.stop()
    elapsed = time.time() - start

    return {
        "train_loss": safe_div(loss_sum, batches),
        "train_main_loss": safe_div(main_loss_sum, batches),
        "train_aux_mode_loss": safe_div(aux_loss_sum, batches),
        "train_spike_sparsity_loss": safe_div(spike_sparse_sum, batches),
        "train_ca1_signal_sparsity_loss": safe_div(ca1_sparse_sum, batches),
        "train_acc": safe_div(correct, total),
        "train_transition_acc": safe_div(trans_correct, trans_total),
        "train_non_transition_acc": safe_div(nontrans_correct, nontrans_total),
        "train_entropy": safe_div(entropy_sum, batches),
        "train_spike_rate": safe_div(spike_sum, batches),
        "train_time_epoch_s": elapsed,
        "train_samples_epoch": samples,
        "num_updates_epoch": updates,
        "backward_calls_epoch": backward_calls,
        "num_batches_epoch": batches,
        "update_ratio_epoch": safe_div(updates, batches),
        "train_energy_epoch_j": energy["energy_j"],
        "train_avg_power_w": energy["avg_power_w"],
        "train_max_power_w": energy["max_power_w"],
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    args: argparse.Namespace,
    prefix: str = "test",
) -> Dict[str, Any]:
    model.eval()
    synchronize(device)

    meter = EnergyMeter(
        device,
        interval=args.energy_interval,
        enabled=not args.no_measure_energy,
    )

    start = time.time()
    meter.start()

    correct = 0
    total = 0

    trans_correct = 0
    trans_total = 0
    nontrans_correct = 0
    nontrans_total = 0

    current_correct = 0
    current_total = 0

    entropy_sum = 0.0
    spike_sum = 0.0

    batches = 0
    samples = 0

    all_true = []
    all_pred = []

    for batch_idx, batch in enumerate(loader, start=1):
        if args.max_test_batches and batch_idx > args.max_test_batches:
            break

        x, y, transition, current_label = batch

        x = x.to(device)
        y = y.to(device)
        transition = transition.to(device)
        current_label = current_label.to(device)

        out = model(x)

        logits, target = align_logits_and_targets(
            extract_logits(out),
            y,
        )

        pred = logits.argmax(dim=-1)

        correct += int((pred == target).sum().item())
        total += int(target.numel())

        mask = transition.bool()

        if mask.any():
            trans_correct += int(
                (pred[mask] == target[mask]).sum().item()
            )
            trans_total += int(mask.sum().item())

        non_mask = ~mask

        if non_mask.any():
            nontrans_correct += int(
                (pred[non_mask] == target[non_mask]).sum().item()
            )
            nontrans_total += int(non_mask.sum().item())

        valid_current = current_label >= 0

        if valid_current.any():
            current_correct += int(
                (
                    current_label[valid_current]
                    == target[valid_current]
                ).sum().item()
            )
            current_total += int(valid_current.sum().item())

        all_true.append(
            target.detach().reshape(-1).cpu().numpy()
        )
        all_pred.append(
            pred.detach().reshape(-1).cpu().numpy()
        )

        entropy_sum += float(prediction_entropy(logits).item())
        spike_sum += extract_spike_rate(out)

        batches += 1
        samples += int(y.shape[0])

    synchronize(device)

    energy = meter.stop()
    elapsed = time.time() - start

    y_true = (
        np.concatenate(all_true)
        if all_true
        else np.array([], dtype=np.int64)
    )

    y_pred = (
        np.concatenate(all_pred)
        if all_pred
        else np.array([], dtype=np.int64)
    )

    return {
        f"{prefix}_acc": safe_div(correct, total),
        f"{prefix}_macro_f1": macro_f1_numpy(
            y_true,
            y_pred,
            num_classes,
        ),
        f"{prefix}_transition_acc": safe_div(
            trans_correct,
            trans_total,
        ),
        f"{prefix}_non_transition_acc": safe_div(
            nontrans_correct,
            nontrans_total,
        ),
        f"{prefix}_current_label_baseline_acc": (
            safe_div(current_correct, current_total)
            if current_total > 0
            else float("nan")
        ),
        f"{prefix}_transition_total": trans_total,
        f"{prefix}_non_transition_total": nontrans_total,
        f"{prefix}_entropy": safe_div(entropy_sum, batches),
        f"{prefix}_spike_rate": safe_div(spike_sum, batches),
        f"{prefix}_infer_time_s": elapsed,
        f"{prefix}_infer_time_per_sample_s": safe_div(elapsed, samples),
        f"{prefix}_samples": samples,
        f"{prefix}_infer_energy_j": energy["energy_j"],
        f"{prefix}_infer_energy_per_sample_j": safe_div(
            energy["energy_j"],
            samples,
        ),
        f"{prefix}_infer_avg_power_w": energy["avg_power_w"],
        f"{prefix}_infer_max_power_w": energy["max_power_w"],
    }


# ============================================================
# CSV / summary
# ============================================================

def write_csv(
    rows: List[Dict[str, Any]],
    path: str,
) -> None:
    ensure_dir(os.path.dirname(path) or ".")

    if not rows:
        return

    fieldnames = sorted(
        set().union(*(row.keys() for row in rows))
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def make_summary(
    rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not rows:
        return []

    def summary_score(row):
        test_acc = float(row.get("test_acc", float("nan")))
        if not math.isnan(test_acc):
            return test_acc
        return float(row.get("val_macro_f1", -1.0))

    best = max(rows, key=summary_score)

    return [dict(best)]


# ============================================================
# Main
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full HippoSNNModel on PAMAP2-Hard-Context."
    )

    parser.add_argument(
        "--model-file",
        type=str,
        default="HippoModel_patched.py",
        help="Path to HippoModel_patched.py.",
    )

    parser.add_argument(
        "--pamap2-data",
        type=str,
        default="fixed_data/pamap2_hard_context.npz",
        help="Unified PAMAP2 .pt or .npz file.",
    )

    parser.add_argument(
        "--dataset-name",
        type=str,
        default="pamap2_normal",
    )

    parser.add_argument(
        "--model-label",
        type=str,
        default="HippoSNN",
    )

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument(
        "--device",
        type=str,
        default=(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        ),
    )

    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-test-batches", type=int, default=0)

    parser.add_argument("--energy-interval", type=float, default=0.05)
    parser.add_argument("--no-measure-energy", action="store_true")
    parser.add_argument("--no-pin-memory", action="store_true")

    parser.add_argument(
        "--output-dir",
        type=str,
        default="result/hippo_full_metrics",
    )

    parser.add_argument("--csv-path", type=str, default="")
    parser.add_argument("--summary-csv-path", type=str, default="")

    # ========================================================
    # Hippo config
    # ========================================================

    parser.add_argument("--mode-dim", type=int, default=4)

    parser.add_argument("--ec-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--dg-neurons", type=int, default=128)
    parser.add_argument("--dg-tau", type=float, default=1.5)
    parser.add_argument("--dg-dt", type=float, default=0.05)
    parser.add_argument("--dg-v-th", type=float, default=0.08)

    parser.add_argument("--no-adaptive-threshold", action="store_true")
    parser.add_argument("--dg-threshold-beta", type=float, default=0.02)
    parser.add_argument("--dg-threshold-decay", type=float, default=0.95)
    parser.add_argument("--dg-refractory-steps", type=int, default=0)

    parser.add_argument("--spike-count-window", type=int, default=8)

    parser.add_argument("--no-membrane-trace", action="store_true")
    parser.add_argument("--no-dg-layernorm", action="store_true")

    parser.add_argument("--ec-to-ca3-dim", type=int, default=0) # 16
    parser.add_argument("--ec-to-ca1-dim", type=int, default=0) # 16

    parser.add_argument(
        "--ca3-type",
        choices=["gru", "lstm", "ssm"],
        default="gru",
    )

    parser.add_argument("--ca3-hidden", type=int, default=128)
    parser.add_argument("--ca3-layers", type=int, default=1)

    parser.add_argument("--ca1-hidden", type=int, default=96)
    parser.add_argument("--ca1-layers", type=int, default=2)

    parser.add_argument("--no-ca1-correction", action="store_true")

    parser.add_argument("--entropy-threshold", type=float, default=0.32)

    parser.add_argument(
        "--gate-mode",
        choices=["hard", "none"],
        default="hard",
    )

    parser.add_argument(
        "--update-policy",
        choices=["model", "full", "random"],
        default="model",
        help="Override the model update decision.",
    )
    parser.add_argument(
        "--random-update-ratio",
        type=float,
        default=0.25,
        help="Per-batch update probability for random updating.",
    )
    parser.add_argument(
        "--ca1-ablation-mode",
        choices=["full", "base_only", "ungated"],
        default="full",
    )
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Do not inspect the test split.",
    )

    parser.add_argument("--aux-mode-weight", type=float, default=0.10)
    parser.add_argument("--spike-sparsity-weight", type=float, default=1e-3)
    parser.add_argument("--ca1-signal-sparsity-weight", type=float, default=1e-2)

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-batches", type=int, default=2)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.smoke_test:
        args.epochs = min(args.epochs, 1)
        args.max_train_batches = args.smoke_batches
        args.max_test_batches = args.smoke_batches

    set_seed(args.seed)
    args._update_rng = random.Random(args.seed + 1000003)
    ensure_dir(args.output_dir)

    if (
        args.device.startswith("cuda")
        and torch.cuda.is_available()
    ):
        device = torch.device(f"cuda:{args.gpu_index}")
    else:
        device = torch.device("cpu")

    info = load_pamap2_dataset(args.pamap2_data)

    mod = load_source_module(
        args.model_file,
        module_name="hippo_model_module",
    )

    train_loader = DataLoader(
        info["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(
            device.type == "cuda"
            and not args.no_pin_memory
        ),
    )
    
    val_loader = DataLoader(
        info["val"],
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(
            device.type == "cuda"
            and not args.no_pin_memory
        ),
    )

    test_loader = (
        None if args.skip_test_evaluation else DataLoader(
            info["test"],
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(
                device.type == "cuda"
                and not args.no_pin_memory
            ),
        )
    )

    model = build_hippo_model(
        mod=mod,
        input_dim=info["input_dim"],
        num_classes=info["num_classes"],
        args=args,
    ).to(device)

    # model.load_state_dict(best_state_dict)
    
    # state_dict = torch.load('result/hippo_full_metrics/best_model.pt', map_location=device)

    # Model detail retained from the formal implementation.
    # model.load_state_dict(state_dict, strict=True)

    params_train = count_trainable_params(model)
    params_total = count_total_params(model)

    flops_per_sample, op_type = estimate_hippo_forward_cost_per_sample(
        seq_len=info["seq_len"],
        input_dim=info["input_dim"],
        num_classes=info["num_classes"],
        args=args,
    )

    flops_per_batch = flops_per_sample * float(args.batch_size)
    c_step = 3.0 * flops_per_batch

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    cost = RunningCost()
    rows: List[Dict[str, Any]] = []

    print("\n" + "=" * 88)
    print(
        "{} | dataset={} | train={} | val={} | test={} | "
        "input_dim={} | seq_len={} | classes={}".format(
            args.model_label,
            args.dataset_name,
            len(info["train"]),
            len(info["val"]),
            len(info["test"]),
            info["input_dim"],
            info["seq_len"],
            info["num_classes"],
        )
    )
    print(
        "params={} | total_params={} | op_type={} | "
        "forward_cost/sample={:.3e}".format(
            params_train,
            params_total,
            op_type,
            flops_per_sample,
        )
    )
    print(
        "Hippo config: ec_dim={} | dg_neurons={} | "
        "ca3={} hidden={} layers={} | ca1_hidden={} layers={} | "
        "mode_dim={}".format(
            args.ec_dim,
            args.dg_neurons,
            args.ca3_type,
            args.ca3_hidden,
            args.ca3_layers,
            args.ca1_hidden,
            args.ca1_layers,
            args.mode_dim,
        )
    )
    
    best_val_score = -1.0
    best_epoch = -1
    best_state_dict = None
    best_row = None

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            args=args,
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            num_classes=info["num_classes"],
            args=args,
            prefix="val",
        )

        cost.train_time_cum += train_metrics["train_time_epoch_s"]

        if not math.isnan(float(train_metrics["train_energy_epoch_j"])):
            cost.train_energy_cum += train_metrics["train_energy_epoch_j"]

        cost.updates_cum += int(train_metrics["num_updates_epoch"])
        cost.c_train_cum = c_step * float(cost.updates_cum)

        val_infer_energy = val_metrics["val_infer_energy_j"]

        total_energy = (
            cost.train_energy_cum
            + (
                val_infer_energy
                if not math.isnan(float(val_infer_energy))
                else 0.0
            )
        )

        row = {
            "model": args.model_label,
            "dataset": args.dataset_name,
            "epoch": epoch,
            "trainable_params": params_train,
            "total_params": params_total,
            "operation_metric_type": op_type,
            "dense_forward_flops_per_sample": flops_per_sample,
            "dense_forward_flops_per_batch": flops_per_batch,
            "dense_train_ops_per_update_proxy": c_step,
            "c_step": c_step,
            "c_train_epoch": c_step * float(train_metrics["num_updates_epoch"]),
            "c_train_cumulative": cost.c_train_cum,
            "num_updates_cumulative": cost.updates_cum,
            "train_time_cumulative_s": cost.train_time_cum,
            "train_energy_cumulative_j": cost.train_energy_cum,
            "total_energy_j": total_energy,

            "ec_dim": args.ec_dim,
            "dg_neurons": args.dg_neurons,
            "spike_count_window": args.spike_count_window,
            "ca3_type": args.ca3_type,
            "ca3_hidden": args.ca3_hidden,
            "ca3_layers": args.ca3_layers,
            "ca1_hidden": args.ca1_hidden,
            "ca1_layers": args.ca1_layers,
            "mode_dim": args.mode_dim,
            "aux_mode_weight": args.aux_mode_weight,
            "spike_sparsity_weight": args.spike_sparsity_weight,
            "ca1_signal_sparsity_weight": args.ca1_signal_sparsity_weight,
        }

        row.update(train_metrics)
        row.update(val_metrics)

        val_score = row.get("val_macro_f1", float("nan"))
        if math.isnan(float(val_score)):
            val_score = row.get("val_acc", float("nan"))

        row["selection_metric"] = "val_macro_f1"
        row["selection_score"] = val_score

        rows.append(row)

        if not math.isnan(float(val_score)) and float(val_score) > best_val_score:
            best_val_score = float(val_score)
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_row = dict(row)

        print(
            "{} | {} | Epoch {:02d} | "
            "train_acc {:.4f} | val_acc {:.4f} | "
            "val_macroF1 {:.4f} | val_trans {:.4f} | val_nontrans {:.4f} | "
            "baseline {:.4f} | spike {:.4f} | "
            "train_loss {:.4f} | aux {:.4f} | "
            "train_time {:.2f}s (cum {:.2f}s) | val_infer {:.2f}s | "
            "train_E {:.2f}J (cum {:.2f}J) | val_E {:.2f}J | total_E {:.2f}J".format(
                args.model_label,
                args.dataset_name,
                epoch,
                row["train_acc"],
                row["val_acc"],
                row.get("val_macro_f1", float("nan")),
                row.get("val_transition_acc", float("nan")),
                row.get("val_non_transition_acc", float("nan")),
                row.get("val_current_label_baseline_acc", float("nan")),
                row.get("val_spike_rate", float("nan")),
                row.get("train_loss", float("nan")),
                row.get("train_aux_mode_loss", float("nan")),
                row["train_time_epoch_s"],
                row["train_time_cumulative_s"],
                row["val_infer_time_s"],
                row["train_energy_epoch_j"],
                row["train_energy_cumulative_j"],
                row["val_infer_energy_j"],
                row["total_energy_j"],
            )
        )

    if best_state_dict is None:
        raise RuntimeError(
            "No best checkpoint was selected. Check validation metrics."
        )

    model.load_state_dict(best_state_dict)
    torch.save(best_state_dict, os.path.join(args.output_dir, "best_model.pt")) 

    if test_loader is None:
        final_test_metrics = {
            "test_acc": float("nan"),
            "test_macro_f1": float("nan"),
            "test_transition_acc": float("nan"),
            "test_non_transition_acc": float("nan"),
            "test_current_label_baseline_acc": float("nan"),
            "test_entropy": float("nan"),
            "test_spike_rate": float("nan"),
            "test_samples": 0,
            "test_infer_time_s": float("nan"),
            "test_infer_energy_j": float("nan"),
        }
    else:
        final_test_metrics = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            num_classes=info["num_classes"],
            args=args,
            prefix="test",
        )
    final_test_metrics["test_evaluated"] = test_loader is not None

    final_row = {
        "model": args.model_label,
        "dataset": args.dataset_name,
        "epoch": best_epoch,
        "best_epoch": best_epoch,
        "best_val_score": best_val_score,
        "selection_metric": "val_macro_f1",
        "update_policy": args.update_policy,
        "entropy_threshold": args.entropy_threshold,
        "random_update_ratio": args.random_update_ratio,
        "trainable_params": params_train,
        "total_params": params_total,
        "operation_metric_type": op_type,
        "dense_forward_flops_per_sample": flops_per_sample,
        "dense_forward_flops_per_batch": flops_per_batch,
        "dense_train_ops_per_update_proxy": c_step,
        "c_step": c_step,
        "c_train_cumulative": cost.c_train_cum,
        "num_updates_cumulative": cost.updates_cum,
        "train_time_cumulative_s": cost.train_time_cum,
        "train_energy_cumulative_j": cost.train_energy_cum,

        # Config logging
        "ec_dim": args.ec_dim,
        "dg_neurons": args.dg_neurons,
        "spike_count_window": args.spike_count_window,
        "ca3_type": args.ca3_type,
        "ca3_hidden": args.ca3_hidden,
        "ca3_layers": args.ca3_layers,
        "ca1_hidden": args.ca1_hidden,
        "ca1_layers": args.ca1_layers,
        "ca1_ablation_mode": args.ca1_ablation_mode,
        "mode_dim": args.mode_dim,
        "aux_mode_weight": args.aux_mode_weight,
        "spike_sparsity_weight": args.spike_sparsity_weight,
        "ca1_signal_sparsity_weight": args.ca1_signal_sparsity_weight,
    }

    if best_row is not None:
        for k, v in best_row.items():
            if k.startswith("train_") or k.startswith("val_"):
                final_row[k] = v

    final_row.update(final_test_metrics)

    final_test_energy = final_test_metrics["test_infer_energy_j"]
    final_row["total_energy_j"] = (
        cost.train_energy_cum
        + (
            final_test_energy
            if not math.isnan(float(final_test_energy))
            else 0.0
        )
    )

    summary_rows = [final_row]

    print(
        "\nFINAL TEST | best_epoch={} | best_val_macroF1={:.4f} | "
        "test_acc={:.4f} | test_macroF1={:.4f} | "
        "test_trans={:.4f} | test_nontrans={:.4f} | val_infer {:.2f}s |  val_E {:.2f}J".format(
            best_epoch,
            best_val_score,
            final_row.get("test_acc", float("nan")),
            final_row.get("test_macro_f1", float("nan")),
            final_row.get("test_transition_acc", float("nan")),
            final_row.get("test_non_transition_acc", float("nan")),
            final_row["val_infer_time_s"],
            final_row["test_infer_energy_j"],
            
        )
    )
    
    csv_path = (
        args.csv_path
        or os.path.join(
            args.output_dir,
            f"{args.model_label}_epoch_metrics.csv",
        )
    )

    summary_path = (
        args.summary_csv_path
        or os.path.join(
            args.output_dir,
            f"{args.model_label}_summary.csv",
        )
    )

    write_csv(rows, csv_path)
    write_csv(make_summary(rows), summary_path)

    print(f"\nSaved epoch CSV: {csv_path}")
    print(f"Saved summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
