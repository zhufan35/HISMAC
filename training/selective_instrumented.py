#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run HISMAC with detailed entropy/selective-update instrumentation.

The original model and training entry are imported and executed without edits.
This wrapper records the model initialization, exact optimizer-step count,
batch-level entropy and skipped-batch statistics.  Test evaluation is
suppressed so threshold runs cannot inspect the test split.
"""

import hashlib
import importlib.util
import csv
import gzip
import json
import os
import random
import socket
import statistics
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as tud


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(BASE, "training", "runner.py")
MODEL = os.path.join(BASE, "models", "hismac.py")
DATA = os.path.join(BASE, "data", "processed", "pamap2_hard_context_39.npz")
TEST_NAN_KEYS = (
    "test_acc",
    "test_macro_f1",
    "test_transition_acc",
    "test_non_transition_acc",
    "test_current_label_baseline_acc",
    "test_infer_time_s",
    "test_infer_time_per_sample_s",
    "test_energy_j",
    "test_infer_energy_j",
    "test_infer_energy_per_sample_j",
    "test_avg_power_w",
    "test_infer_avg_power_w",
    "test_max_power_w",
    "test_infer_max_power_w",
    "test_entropy",
    "test_spike_rate",
    "test_samples",
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_digest(model):
    digest = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state):
        value = state[key]
        digest.update(key.encode("utf-8"))
        if torch.is_tensor(value):
            digest.update(
                value.detach().cpu().contiguous().numpy().tobytes()
            )
        else:
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def ordered_digest(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(("%s\n" % int(value)).encode("ascii"))
    return digest.hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_wrapper_args(argv):
    parsed = {
        "tag": "run",
        "out": ".",
        "suppress_test": False,
        "power_out": None,
        "update_schedule": None,
        "batch_order_plan": None,
        "snapshot_dir": None,
        "batch_trace": None,
        "run_family": "instrumented_paired",
    }
    rest = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value in (
            "--tag", "--out", "--power-out", "--update-schedule",
            "--batch-order-plan", "--snapshot-dir", "--batch-trace",
            "--run-family",
        ):
            parsed[value[2:].replace("-", "_")] = argv[index + 1]
            index += 2
            continue
        if value == "--suppress-test":
            parsed["suppress_test"] = True
            index += 1
            continue
        rest.append(value)
        index += 1
    return parsed, rest


class PowerSampler(object):
    def __init__(self, nvml, handle):
        self.nvml = nvml
        self.handle = handle
        self.stop_event = threading.Event()
        self.thread = None
        self.rows = []
        self.started = time.monotonic()

    def _run(self):
        while not self.stop_event.is_set():
            elapsed = time.monotonic() - self.started
            row = {
                "timestamp_monotonic_s": elapsed,
                "actual_sample_interval_s": "",
                "power_mW": "",
                "temperature_c": "",
                "sm_clock_mhz": "",
                "mem_clock_mhz": "",
                "gpu_util_pct": "",
                "memory_util_pct": "",
            }
            if self.rows:
                row["actual_sample_interval_s"] = (
                    elapsed - self.rows[-1]["timestamp_monotonic_s"]
                )
            try:
                row["power_mW"] = int(
                    self.nvml.nvmlDeviceGetPowerUsage(self.handle)
                )
            except Exception:
                pass
            try:
                row["temperature_c"] = int(
                    self.nvml.nvmlDeviceGetTemperature(
                        self.handle, self.nvml.NVML_TEMPERATURE_GPU
                    )
                )
            except Exception:
                pass
            try:
                util = self.nvml.nvmlDeviceGetUtilizationRates(
                    self.handle
                )
                row["gpu_util_pct"] = int(util.gpu)
                row["memory_util_pct"] = int(util.memory)
            except Exception:
                pass
            try:
                row["sm_clock_mhz"] = int(
                    self.nvml.nvmlDeviceGetClockInfo(
                        self.handle, self.nvml.NVML_CLOCK_SM
                    )
                )
                row["mem_clock_mhz"] = int(
                    self.nvml.nvmlDeviceGetClockInfo(
                        self.handle, self.nvml.NVML_CLOCK_MEM
                    )
                )
            except Exception:
                pass
            self.rows.append(row)
            self.stop_event.wait(0.1)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        return self.rows


def energy_counter(nvml, handle):
    try:
        return int(nvml.nvmlDeviceGetTotalEnergyConsumption(handle)), ""
    except Exception as exc:
        return None, "%s: %s" % (type(exc).__name__, exc)


def trapezoid_energy(rows):
    points = [
        (float(row["timestamp_monotonic_s"]), float(row["power_mW"]))
        for row in rows if row["power_mW"] != ""
    ]
    if len(points) < 2:
        return None
    return sum(
        0.5 * (p0 + p1) * (t1 - t0)
        for (t0, p0), (t1, p1) in zip(points, points[1:])
    ) / 1000.0


def main():
    wrapper, rest = parse_wrapper_args(sys.argv[1:])
    os.makedirs(wrapper["out"], exist_ok=True)
    os.makedirs(
        os.path.join(wrapper["out"], "artifacts"), exist_ok=True
    )

    entry = load_module(ENTRY, "step164_entry")
    power_enabled = wrapper["power_out"] is not None
    power_capture = {
        "nvml": None,
        "handle": None,
        "sampler": None,
        "events": [],
        "idle": [],
        "uuid": None,
    }

    def record_power_event(name, epoch=None):
        if not power_enabled:
            return
        value, error = energy_counter(
            power_capture["nvml"], power_capture["handle"]
        )
        power_capture["events"].append(
            {
                "event": name,
                "epoch": epoch,
                "timestamp_monotonic_s": (
                    time.monotonic() - power_capture["sampler"].started
                ),
                "energy_counter_mJ": value,
                "error": error,
            }
        )

    def idle_window(label, seconds):
        if not power_enabled or seconds <= 0:
            return
        torch.cuda.synchronize()
        before, before_error = energy_counter(
            power_capture["nvml"], power_capture["handle"]
        )
        started = time.monotonic()
        time.sleep(float(seconds))
        torch.cuda.synchronize()
        ended = time.monotonic()
        after, after_error = energy_counter(
            power_capture["nvml"], power_capture["handle"]
        )
        power_capture["idle"].append(
            {
                "label": label,
                "duration_s": ended - started,
                "energy_counter_begin_mJ": before,
                "energy_counter_end_mJ": after,
                "counter_delta_j": (
                    (after - before) / 1000.0
                    if before is not None and after is not None else None
                ),
                "counter_error": before_error or after_error,
            }
        )

    if power_enabled:
        try:
            import pynvml as nvml
        except Exception as exc:
            raise RuntimeError(
                "power measurement requested but pynvml is unavailable: %s"
                % repr(exc)
            )
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
        uuid = nvml.nvmlDeviceGetUUID(handle)
        power_capture["nvml"] = nvml
        power_capture["handle"] = handle
        power_capture["uuid"] = (
            uuid.decode("utf-8", "replace")
            if isinstance(uuid, bytes) else str(uuid)
        )
        power_capture["sampler"] = PowerSampler(nvml, handle)
        power_capture["sampler"].start()
        record_power_event("process_start")
        torch.cuda.synchronize()
        time.sleep(10.0)
        idle_window("idle_pre", 30.0)
        record_power_event("training_setup_start")

    capture = {
        "init": None,
        "cfg": None,
        "model": None,
        "orders": [],
        "records": [],
        "steps": 0,
        "backward_calls": 0,
        "epoch": 0,
        "schedule": None,
        "batch_order_plan": None,
        "epoch_batch_offset": 0,
        "snapshot_epochs": set((0, 1, 3, 5, 10, 15)),
        "snapshots": {},
        "snapshot_io_time_s": 0.0,
    }
    if wrapper["update_schedule"]:
        with open(
            wrapper["update_schedule"], encoding="utf-8"
        ) as handle_schedule:
            capture["schedule"] = json.load(handle_schedule)
    if wrapper["batch_order_plan"]:
        with open(
            wrapper["batch_order_plan"], encoding="utf-8"
        ) as handle_order:
            capture["batch_order_plan"] = json.load(handle_order)

    snapshot_dir = wrapper["snapshot_dir"]
    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)

    def save_snapshot(model, epoch):
        if (
            not snapshot_dir
            or int(epoch) not in capture["snapshot_epochs"]
        ):
            return
        state = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        }
        path = os.path.join(snapshot_dir, "epoch%02d.pt" % int(epoch))
        started = time.monotonic()
        torch.save(state, path)
        elapsed = time.monotonic() - started
        capture["snapshot_io_time_s"] += elapsed
        capture["snapshots"][str(int(epoch))] = {
            "path": path,
            "sha256": sha256(path),
            "state_sha256": state_digest(model),
            "save_io_s": elapsed,
        }

    real_load = entry.load_source_module

    def instrumented_load(path, module_name=None):
        module = real_load(path, module_name=module_name)
        original = module.HippoSNNModel

        class Wrapped(original):
            def __init__(self, cfg, *args, **kwargs):
                super(Wrapped, self).__init__(cfg, *args, **kwargs)
                if capture["init"] is None:
                    capture["init"] = state_digest(self)
                    try:
                        capture["cfg"] = dict(vars(cfg))
                    except Exception:
                        capture["cfg"] = None
                    capture["model"] = self
                    save_snapshot(self, 0)

            def forward(self, x, *args, **kwargs):
                output = super(Wrapped, self).forward(
                    x, *args, **kwargs
                )
                if self.training:
                    if capture["schedule"] is not None:
                        epoch_key = str(capture["epoch"])
                        batch_index = sum(
                            1 for record in capture["records"]
                            if record["epoch"] == capture["epoch"]
                        )
                        epoch_plan = capture["schedule"]["epochs"][
                            epoch_key
                        ]
                        if batch_index >= len(
                            epoch_plan["update_mask"]
                        ):
                            raise RuntimeError(
                                "Random-update schedule exhausted at "
                                "epoch %s batch %d"
                                % (epoch_key, batch_index)
                            )
                        output["should_update"] = torch.tensor(
                            bool(epoch_plan["update_mask"][batch_index]),
                            device=x.device,
                        )
                    should_update = output.get(
                        "should_update",
                        torch.tensor(True, device=x.device),
                    )
                    if torch.is_tensor(should_update):
                        update = (
                            bool(
                                should_update.detach()
                                .float()
                                .mean()
                                .item()
                                > 0.5
                            )
                            if should_update.dim() == 0
                            else True
                        )
                    else:
                        update = (
                            bool(should_update)
                            if should_update is not None
                            else True
                        )
                    logits = output["logits"]
                    if logits.dim() == 3:
                        logits = logits[:, -1, :]
                    batch_size = int(x.shape[0])
                    offset = capture["epoch_batch_offset"]
                    order = (
                        capture["orders"][-1]
                        if capture["orders"] else []
                    )
                    batch_indices = order[offset:offset + batch_size]
                    if len(batch_indices) != batch_size:
                        raise RuntimeError(
                            "Batch-order slice mismatch at epoch %d, "
                            "offset %d, size %d"
                            % (capture["epoch"], offset, batch_size)
                        )
                    capture["records"].append(
                        {
                            "epoch": capture["epoch"],
                            "batch_idx": sum(
                                1 for record in capture["records"]
                                if record["epoch"] == capture["epoch"]
                            ) + 1,
                            "global_batch_idx": len(capture["records"]) + 1,
                            "batch_size": batch_size,
                            "batch_indices_sha256": ordered_digest(
                                batch_indices
                            ),
                            "entropy": float(
                                output["entropy"]
                                .detach()
                                .cpu()
                                .item()
                            ),
                            "update": update,
                            "optimizer_steps_cumulative": capture["steps"],
                            "prediction": logits.argmax(-1)
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.int64)
                            .tolist(),
                            "target": None,
                        }
                    )
                    capture["epoch_batch_offset"] += batch_size
                return output

            def compute_loss(
                self, outputs, targets=None, *args, **kwargs
            ):
                losses = super(Wrapped, self).compute_loss(
                    outputs, targets, *args, **kwargs
                )
                if self.training and capture["records"]:
                    try:
                        aligned_logits, aligned_target = (
                            entry.align_logits_and_targets(
                                entry.extract_logits(outputs),
                                targets,
                            )
                        )
                        activity_ce = F.cross_entropy(
                            aligned_logits,
                            aligned_target,
                            reduction="sum",
                        )
                        prediction = aligned_logits.argmax(-1)
                        record = capture["records"][-1]
                        target_values = (
                            aligned_target.detach()
                            .cpu()
                            .numpy()
                            .astype(np.int64)
                            .tolist()
                        )
                        record["target"] = target_values
                        record["ce_preupdate"] = float(
                            activity_ce.detach().cpu().item()
                        )
                        record["correct_preupdate"] = int(
                            (prediction == aligned_target)
                            .sum().detach().cpu().item()
                        )
                        record["class_counts"] = {
                            str(value): target_values.count(value)
                            for value in sorted(set(target_values))
                        }
                        mode_truth = kwargs.get("mode_targets")
                        if mode_truth is not None:
                            mode_values = (
                                mode_truth.detach()
                                .cpu()
                                .numpy()
                                .astype(np.int64)
                                .tolist()
                            )
                            record["missing_mode_counts"] = {
                                str(value): mode_values.count(value)
                                for value in sorted(set(mode_values))
                            }
                    except Exception:
                        pass
                return losses

        module.HippoSNNModel = Wrapped
        return module

    entry.load_source_module = instrumented_load

    real_sampler_iter = tud.RandomSampler.__iter__

    def instrumented_sampler_iter(sampler):
        capture["epoch"] += 1
        capture["epoch_batch_offset"] = 0
        record_power_event(
            "train_start", epoch=capture["epoch"]
        )
        if capture["batch_order_plan"] is not None:
            epoch_key = str(capture["epoch"])
            indices = [
                int(value)
                for value in capture["batch_order_plan"]["epochs"][
                    epoch_key
                ]
            ]
            if len(indices) != len(sampler.data_source):
                raise RuntimeError(
                    "Batch-order plan length mismatch at epoch %d"
                    % capture["epoch"]
                )
        else:
            indices = list(real_sampler_iter(sampler))
        capture["orders"].append(indices)
        return iter(indices)

    tud.RandomSampler.__iter__ = instrumented_sampler_iter

    real_adamw_step = torch.optim.AdamW.step

    def counted_adamw_step(optimizer, *args, **kwargs):
        capture["steps"] += 1
        if capture["records"]:
            capture["records"][-1][
                "optimizer_steps_cumulative"
            ] = capture["steps"]
        return real_adamw_step(optimizer, *args, **kwargs)

    torch.optim.AdamW.step = counted_adamw_step

    real_backward = torch.Tensor.backward

    def counted_backward(tensor, *args, **kwargs):
        capture["backward_calls"] += 1
        return real_backward(tensor, *args, **kwargs)

    torch.Tensor.backward = counted_backward

    real_evaluate = entry.evaluate

    def evaluate_with_power(**kwargs):
        prefix = kwargs.get("prefix")
        epoch = capture["epoch"] if prefix == "val" else None
        if prefix == "val":
            record_power_event("val_start", epoch=epoch)
        if wrapper["suppress_test"] and prefix == "test":
            result = {key: float("nan") for key in TEST_NAN_KEYS}
        else:
            result = real_evaluate(**kwargs)
        if prefix == "val":
            record_power_event("val_end", epoch=epoch)
            if capture["model"] is not None:
                save_snapshot(capture["model"], epoch)
        return result

    entry.evaluate = evaluate_with_power

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    sys.argv = [ENTRY] + rest
    error = None
    try:
        entry.main()
    except Exception as exc:
        error = repr(exc)
        print("[step164] entry failed: %s" % error, flush=True)
    record_power_event("training_end")
    torch.cuda.synchronize()
    time.sleep(10.0)
    idle_window("idle_post", 30.0)
    record_power_event("process_end")
    power_rows = (
        power_capture["sampler"].stop()
        if power_enabled else []
    )
    wall_s = time.time() - started
    peak_gb = (
        torch.cuda.max_memory_allocated() / 1024.0 ** 3
        if torch.cuda.is_available() else float("nan")
    )

    def group_stats(records):
        samples = sum(int(record["batch_size"]) for record in records)
        correct = sum(int(record["correct_preupdate"]) for record in records)
        ce_sum = sum(float(record["ce_preupdate"]) for record in records)
        entropy = np.asarray(
            [record["entropy"] for record in records],
            dtype=np.float64,
        )
        return {
            "n_batches": len(records),
            "updates": sum(1 for record in records if record["update"]),
            "batch_size": samples,
            "ce_sum": ce_sum,
            "correct": correct,
            "ce_mean": ce_sum / float(samples) if samples else float("nan"),
            "acc_pct": (
                100.0 * correct / float(samples)
                if samples else float("nan")
            ),
            "entropy_sd": (
                float(entropy.std(ddof=1))
                if len(entropy) > 1 else float("nan")
            ),
            "entropy_p10": float(np.percentile(entropy, 10)),
            "entropy_p50": float(np.percentile(entropy, 50)),
            "entropy_p90": float(np.percentile(entropy, 90)),
        }

    epoch_stats = []
    for epoch in sorted(
        set(record["epoch"] for record in capture["records"])
    ):
        records = [
            record for record in capture["records"]
            if record["epoch"] == epoch
        ]
        updates = [record for record in records if record["update"]]
        skips = [record for record in records if not record["update"]]
        all_stats = group_stats(records)
        update_stats = group_stats(updates) if updates else {}
        skip_stats = group_stats(skips) if skips else {}
        class_counts = {}
        mode_counts = {}
        for record in skips:
            for key, value in record.get(
                "class_counts", {}
            ).items():
                class_counts[key] = class_counts.get(key, 0) + value
            for key, value in record.get(
                "missing_mode_counts", {}
            ).items():
                mode_counts[key] = mode_counts.get(key, 0) + value
        epoch_stats.append(
            {
                "epoch": epoch,
                "n_batches": all_stats["n_batches"],
                "updates": all_stats["updates"],
                "skips": all_stats["n_batches"] - all_stats["updates"],
                "update_rate": (
                    all_stats["updates"] / float(all_stats["n_batches"])
                    if all_stats["n_batches"] else 0.0
                ),
                "entropy_min": min(
                    record["entropy"] for record in records
                ),
                "entropy_sd": all_stats["entropy_sd"],
                "entropy_p10": all_stats["entropy_p10"],
                "entropy_mean": statistics.mean(
                    record["entropy"] for record in records
                ),
                "entropy_p50": all_stats["entropy_p50"],
                "entropy_p90": all_stats["entropy_p90"],
                "entropy_max": max(
                    record["entropy"] for record in records
                ),
                "train_ce_all": all_stats["ce_mean"],
                "train_acc_all_pct": all_stats["acc_pct"],
                "updated_sample_count": update_stats.get("batch_size", 0),
                "skipped_sample_count": skip_stats.get("batch_size", 0),
                "train_ce_updated": update_stats.get(
                    "ce_mean", float("nan")
                ),
                "train_ce_skipped": skip_stats.get(
                    "ce_mean", float("nan")
                ),
                "train_acc_updated_pct": update_stats.get(
                    "acc_pct", float("nan")
                ),
                "train_acc_skipped_pct": skip_stats.get(
                    "acc_pct", float("nan")
                ),
                "skipped_class_counts": class_counts,
                "skipped_missing_mode_counts": mode_counts,
            }
        )

    if wrapper["batch_trace"]:
        batch_trace_path = wrapper["batch_trace"]
        batch_trace_dir = os.path.dirname(batch_trace_path)
        if batch_trace_dir and not os.path.isdir(batch_trace_dir):
            os.makedirs(batch_trace_dir)
        trace_fields = [
            "run_id", "strategy", "seed", "epoch", "batch_idx",
            "global_batch_idx", "batch_size", "batch_indices_sha256",
            "entropy_preupdate", "ce_preupdate", "correct_preupdate",
            "update_decision", "optimizer_steps_cumulative",
            "missing_mode_counts", "class_counts",
        ]
        strategy = wrapper["tag"].split("_s", 1)[0]
        seed = int(wrapper["tag"].rsplit("_s", 1)[1])
        with gzip.open(
            batch_trace_path, "wt", newline="", encoding="utf-8"
        ) as handle_trace:
            writer = csv.DictWriter(
                handle_trace, fieldnames=trace_fields
            )
            writer.writeheader()
            for record in capture["records"]:
                writer.writerow(
                    {
                        "run_id": wrapper["tag"],
                        "strategy": strategy,
                        "seed": seed,
                        "epoch": record["epoch"],
                        "batch_idx": record["batch_idx"],
                        "global_batch_idx": record["global_batch_idx"],
                        "batch_size": record["batch_size"],
                        "batch_indices_sha256": record[
                            "batch_indices_sha256"
                        ],
                        "entropy_preupdate": record["entropy"],
                        "ce_preupdate": record.get(
                            "ce_preupdate", "NA"
                        ),
                        "correct_preupdate": record.get(
                            "correct_preupdate", "NA"
                        ),
                        "update_decision": int(record["update"]),
                        "optimizer_steps_cumulative": record[
                            "optimizer_steps_cumulative"
                        ],
                        "missing_mode_counts": json.dumps(
                            record.get("missing_mode_counts", {}),
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        "class_counts": json.dumps(
                            record.get("class_counts", {}),
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    }
                )

    power_summary = None
    if power_enabled:
        power_dir = wrapper["power_out"]
        os.makedirs(power_dir, exist_ok=True)
        event_path = os.path.join(power_dir, "power_events.csv")
        trace_path = os.path.join(power_dir, "power_trace.csv")
        with open(
            event_path, "w", newline="", encoding="utf-8"
        ) as handle_out:
            fields = [
                "event", "epoch", "timestamp_monotonic_s",
                "energy_counter_mJ", "error",
            ]
            writer = csv.DictWriter(handle_out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(power_capture["events"])
        with open(
            trace_path, "w", newline="", encoding="utf-8"
        ) as handle_out:
            fields = [
                "timestamp_monotonic_s",
                "actual_sample_interval_s", "power_mW",
                "temperature_c", "sm_clock_mhz", "mem_clock_mhz",
                "gpu_util_pct", "memory_util_pct",
            ]
            writer = csv.DictWriter(handle_out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(power_rows)

        event_index = {
            (event["event"], event["epoch"]): event
            for event in power_capture["events"]
        }
        epoch_power = []
        for epoch in sorted(
            event["epoch"] for event in power_capture["events"]
            if event["event"] == "train_start"
        ):
            train_start = event_index[("train_start", epoch)]
            val_start = event_index.get(("val_start", epoch))
            val_end = event_index.get(("val_end", epoch))
            if val_start is None or val_end is None:
                continue

            def interval(a, b):
                energy_delta = (
                    (b["energy_counter_mJ"] - a["energy_counter_mJ"])
                    / 1000.0
                    if a["energy_counter_mJ"] is not None
                    and b["energy_counter_mJ"] is not None else None
                )
                selected = [
                    row for row in power_rows
                    if a["timestamp_monotonic_s"]
                    <= row["timestamp_monotonic_s"]
                    <= b["timestamp_monotonic_s"]
                ]
                return {
                    "duration_s": (
                        b["timestamp_monotonic_s"]
                        - a["timestamp_monotonic_s"]
                    ),
                    "counter_energy_j": energy_delta,
                    "integrated_energy_j": trapezoid_energy(selected),
                }

            train_power = interval(train_start, val_start)
            val_power = interval(val_start, val_end)
            epoch_power.extend([
                {
                    "epoch": epoch,
                    "phase": "train",
                    **train_power,
                },
                {
                    "epoch": epoch,
                    "phase": "val",
                    **val_power,
                },
            ])
        with open(
            os.path.join(power_dir, "training_per_epoch.csv"),
            "w", newline="", encoding="utf-8",
        ) as handle_out:
            fields = [
                "epoch", "phase", "duration_s",
                "counter_energy_j", "integrated_energy_j",
            ]
            writer = csv.DictWriter(handle_out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(epoch_power)
        active_events = [
            event for event in power_capture["events"]
            if event["event"] in ("train_start", "training_end")
        ]
        total_train_energy = None
        total_train_duration = None
        if len(active_events) >= 2:
            first = active_events[0]
            last = active_events[-1]
            if (
                first["energy_counter_mJ"] is not None
                and last["energy_counter_mJ"] is not None
            ):
                total_train_energy = (
                    last["energy_counter_mJ"]
                    - first["energy_counter_mJ"]
                ) / 1000.0
            total_train_duration = (
                last["timestamp_monotonic_s"]
                - first["timestamp_monotonic_s"]
            )
        power_summary = {
            "enabled": True,
            "host": socket.gethostname(),
            "gpu_uuid": power_capture["uuid"],
            "primary_method": "nvml_total_energy_counter",
            "counter_supported": all(
                event["energy_counter_mJ"] is not None
                for event in power_capture["events"]
            ),
            "events": power_capture["events"],
            "idle": power_capture["idle"],
            "epoch_phases": epoch_power,
            "train_stage_energy_j": total_train_energy,
            "train_stage_duration_s": total_train_duration,
            "scope": (
                "NVML-reported GPU board energy; excludes CPU, host, "
                "storage, display and wearable-device energy."
            ),
        }
        with open(
            os.path.join(power_dir, "power_summary.json"),
            "w", encoding="utf-8",
        ) as handle_out:
            json.dump(
                power_summary, handle_out, indent=2,
                ensure_ascii=False,
            )

    entry_epoch_rows = {}
    entry_epoch_path = os.path.join(
        wrapper["out"], "epoch_metrics.csv"
    )
    if os.path.isfile(entry_epoch_path):
        with open(
            entry_epoch_path, newline="", encoding="utf-8-sig"
        ) as handle_epoch:
            entry_epoch_rows = {
                int(row["epoch"]): row
                for row in csv.DictReader(handle_epoch)
            }
    power_by_epoch = {}
    if power_summary is not None:
        for row in power_summary["epoch_phases"]:
            power_by_epoch[
                (int(row["epoch"]), row["phase"])
            ] = row
    epoch_output = []
    cumulative_energy = 0.0
    strategy = wrapper["tag"].split("_s", 1)[0]
    seed = int(wrapper["tag"].rsplit("_s", 1)[1])
    for stats in epoch_stats:
        epoch = int(stats["epoch"])
        source = entry_epoch_rows.get(epoch, {})
        train_power = power_by_epoch.get((epoch, "train"), {})
        val_power = power_by_epoch.get((epoch, "val"), {})
        train_energy = train_power.get("counter_energy_j")
        val_energy = val_power.get("counter_energy_j")
        if (
            train_energy is not None
            and val_energy is not None
        ):
            cumulative_energy += (
                float(train_energy) + float(val_energy)
            )
        epoch_output.append(
            {
                "run_id": wrapper["tag"],
                "strategy": strategy,
                "seed": seed,
                "epoch": epoch,
                "train_batches": stats["n_batches"],
                "optimizer_steps": stats["updates"],
                "update_ratio": stats["update_rate"],
                "entropy_mean": stats["entropy_mean"],
                "entropy_sd": stats["entropy_sd"],
                "entropy_q10": stats["entropy_p10"],
                "entropy_q50": stats["entropy_p50"],
                "entropy_q90": stats["entropy_p90"],
                "train_ce_all": stats["train_ce_all"],
                "train_acc_all_pct": stats["train_acc_all_pct"],
                "updated_sample_count": stats[
                    "updated_sample_count"
                ],
                "skipped_sample_count": stats[
                    "skipped_sample_count"
                ],
                "train_ce_updated": stats["train_ce_updated"],
                "train_ce_skipped": stats["train_ce_skipped"],
                "train_acc_updated_pct": stats[
                    "train_acc_updated_pct"
                ],
                "train_acc_skipped_pct": stats[
                    "train_acc_skipped_pct"
                ],
                "val_acc_pct": 100.0 * float(
                    source.get("val_acc", "nan")
                ),
                "val_macro_f1_pct": 100.0 * float(
                    source.get("val_macro_f1", "nan")
                ),
                "val_dacc_pct": 100.0 * float(
                    source.get("val_transition_acc", "nan")
                ),
                "epoch_train_s": train_power.get("duration_s", "NA"),
                "epoch_val_s": val_power.get("duration_s", "NA"),
                "epoch_train_energy_j": (
                    train_energy
                    if train_energy is not None else "NA"
                ),
                "epoch_val_energy_j": (
                    val_energy if val_energy is not None else "NA"
                ),
                "cumulative_trainval_energy_j": (
                    cumulative_energy
                    if train_energy is not None
                    and val_energy is not None else "NA"
                ),
                "lr": source.get("lr", "NA"),
            }
        )
    if epoch_output:
        with open(
            os.path.join(wrapper["out"], "epoch_metrics_step185.csv"),
            "w", newline="", encoding="utf-8",
        ) as handle_epoch_out:
            writer = csv.DictWriter(
                handle_epoch_out, fieldnames=list(epoch_output[0])
            )
            writer.writeheader()
            writer.writerows(epoch_output)

    checkpoint = os.path.join(
        wrapper["out"], "artifacts", "best_model.pt"
    )
    checkpoint_sha = (
        sha256(checkpoint) if os.path.isfile(checkpoint) else None
    )
    instrumentation = {
        "run_id": wrapper["tag"],
        "run_family": wrapper["run_family"],
        "entry_script": ENTRY,
        "entry_script_sha256": sha256(ENTRY),
        "model_file": MODEL,
        "model_file_sha256": sha256(MODEL),
        "data": DATA,
        "data_sha256": sha256(DATA),
        "argv": rest,
        "init_state_sha256": capture["init"],
        "resolved_config": capture["cfg"],
        "num_epoch_index_sequences": len(capture["orders"]),
        "batch_order_sha256": ordered_digest(
            value for order in capture["orders"] for value in order
        ),
        "batch_order_plan": wrapper["batch_order_plan"],
        "total_optimizer_steps": capture["steps"],
        "total_train_batches": len(capture["records"]),
        "total_backward_calls": capture["backward_calls"],
        "batch_records": len(capture["records"]),
        "epoch_gate_stats": epoch_stats,
        "checkpoint": checkpoint if os.path.isfile(checkpoint) else None,
        "checkpoint_sha256": checkpoint_sha,
        "peak_gpu_memory_train_GB": peak_gb,
        "wall_s": wall_s,
        "snapshot_io_time_s": capture["snapshot_io_time_s"],
        "snapshots": capture["snapshots"],
        "power_summary_path": (
            os.path.join(wrapper["power_out"], "power_summary.json")
            if power_enabled else None
        ),
        "main_error": error,
        "test_evaluated": False,
        "update_schedule": wrapper["update_schedule"],
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "cpu"
        ),
        "torch": torch.__version__,
    }
    with open(
        os.path.join(wrapper["out"], "instrumentation.json"),
        "w", encoding="utf-8",
    ) as handle:
        json.dump(
            instrumentation, handle, indent=2, ensure_ascii=False
        )
    print(
        "[step164] tag=%s init=%s epochs=%d steps=%d/%d "
        "peak=%.4fGB wall=%.1fs error=%s"
        % (
            wrapper["tag"],
            (capture["init"] or "NA")[:16],
            len(epoch_stats),
            capture["steps"],
            len(capture["records"]),
            peak_gb,
            wall_s,
            error,
        ),
        flush=True,
    )
    if power_enabled:
        try:
            power_capture["nvml"].nvmlShutdown()
        except Exception:
            pass
    if error is not None:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
