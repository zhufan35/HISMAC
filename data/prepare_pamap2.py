#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Build unified PAMAP2-Hard-Context dataset.

Design:
- Subject-independent split.
- Confusable/hard activity subset.
- Remove invalid orientation columns.
- Windowed sequence classification.
- Sensor degradation / transition modes:
    transition 0: full sensor
    transition 1: drop hand IMU
    transition 2: drop chest IMU
    transition 3: drop ankle IMU

Output:
- One unified .pt file:
    pamap2_hard_context.pt

Optional:
- One unified .npz file:
    pamap2_hard_context.npz

Unified keys:
    X_train: [N_train, T, C] float32
    y_train: [N_train] int64
    transition_train: [N_train] int64

    X_val: [N_val, T, C] float32
    y_val: [N_val] int64
    transition_val: [N_val] int64

    X_test: [N_test, T, C] float32
    y_test: [N_test] int64
    transition_test: [N_test] int64

Extra diagnostic keys:
    y_seq_train / y_seq_val / y_seq_test
    subject_train / subject_val / subject_test
    activity_id_train / activity_id_val / activity_id_test

    meta
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


# ============================================================
# PAMAP2 activity definitions
# ============================================================

ACTIVITY_NAME = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "nordic_walking",
    9: "watching_tv",
    10: "computer_work",
    11: "car_driving",
    12: "ascending_stairs",
    13: "descending_stairs",
    16: "vacuum_cleaning",
    17: "ironing",
    18: "folding_laundry",
    19: "house_cleaning",
    20: "playing_soccer",
    24: "rope_jumping",
}


HARD_ACTIVITY_IDS = [
    1,   # lying
    2,   # sitting
    3,   # standing
    4,   # walking
    5,   # running
    6,   # cycling
    7,   # nordic walking
    12,  # ascending stairs
    13,  # descending stairs
    16,  # vacuum cleaning
    17,  # ironing
    24,  # rope jumping
]


DEFAULT_TRAIN_SUBJECTS = [101, 102, 103, 104, 105, 108]
DEFAULT_VAL_SUBJECTS = [106]
DEFAULT_TEST_SUBJECTS = [107, 109]


# ============================================================
# Feature columns
# ============================================================

def get_feature_columns(
    remove_orientation: bool = True,
    keep_heart_rate: bool = True,
) -> List[int]:
    """
    PAMAP2 has 54 columns, 0-based indexing:
        0: timestamp
        1: activityID
        2: heart rate
        3-19: hand IMU
        20-36: chest IMU
        37-53: ankle IMU

    Within each 17-column IMU block:
        offset 0: temperature
        offset 1-3: acc16
        offset 4-6: acc6
        offset 7-9: gyro
        offset 10-12: magnetometer
        offset 13-16: orientation, usually treated as invalid in PAMAP2
    """
    cols = []

    if keep_heart_rate:
        cols.append(2)

    imu_blocks = [
        range(3, 20),    # hand
        range(20, 37),   # chest
        range(37, 54),   # ankle
    ]

    for block in imu_blocks:
        block = list(block)
        if remove_orientation:
            block = block[:13]
        cols.extend(block)

    return cols


def get_sensor_feature_indices(feature_cols: List[int]) -> Dict[str, List[int]]:
    """
    Return feature-space indices for hand/chest/ankle after feature filtering.

    These are indices in X[:, :, feature_index], not original PAMAP2 column IDs.
    """
    original_to_feature = {c: i for i, c in enumerate(feature_cols)}

    hand_cols = list(range(3, 20))
    chest_cols = list(range(20, 37))
    ankle_cols = list(range(37, 54))

    hand_idx = [original_to_feature[c] for c in hand_cols if c in original_to_feature]
    chest_idx = [original_to_feature[c] for c in chest_cols if c in original_to_feature]
    ankle_idx = [original_to_feature[c] for c in ankle_cols if c in original_to_feature]

    return {
        "hand": hand_idx,
        "chest": chest_idx,
        "ankle": ankle_idx,
    }


# ============================================================
# Loading and preprocessing
# ============================================================

def read_subject_file(path: Path, subject_id: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    arr = np.loadtxt(path, dtype=np.float32)

    if arr.ndim != 2 or arr.shape[1] != 54:
        raise ValueError(f"{path} expected shape [N, 54], got {arr.shape}")

    df = pd.DataFrame(arr)
    df["subject"] = subject_id
    return df


def interpolate_subject_df(df: pd.DataFrame, feature_cols: List[int]) -> pd.DataFrame:
    """
    Interpolate missing sensor values within one subject file.
    Activity labels are not interpolated.
    """
    df = df.copy()
    df = df.sort_values(0).reset_index(drop=True)

    sensor_df = df[feature_cols].copy()
    sensor_df = sensor_df.interpolate(method="linear", limit_direction="both")
    sensor_df = sensor_df.ffill().bfill()
    sensor_df = sensor_df.fillna(0.0)

    df[feature_cols] = sensor_df
    return df


def load_all_protocol(
    root: Path,
    subjects: List[int],
    feature_cols: List[int],
    activity_ids: List[int],
) -> pd.DataFrame:
    """
    Load selected PAMAP2 Protocol subject files.
    """
    protocol_dir = root / "Protocol"

    dfs = []
    for sid in subjects:
        file_path = protocol_dir / f"subject{sid}.dat"
        df = read_subject_file(file_path, sid)
        df = interpolate_subject_df(df, feature_cols)

        df = df[df[1].astype(int).isin(activity_ids)].copy()
        dfs.append(df)

    if len(dfs) == 0:
        raise RuntimeError("No subject data loaded.")

    return pd.concat(dfs, axis=0, ignore_index=True)


def fit_standardizer(
    df: pd.DataFrame,
    feature_cols: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit mean/std on train split only.
    """
    x = df[feature_cols].to_numpy(dtype=np.float32)

    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    return mean.astype(np.float32), std.astype(np.float32)


def standardize_df(
    df: pd.DataFrame,
    feature_cols: List[int],
    mean: np.ndarray,
    std: np.ndarray,
) -> pd.DataFrame:
    df = df.copy()
    x = df[feature_cols].to_numpy(dtype=np.float32)
    x = (x - mean) / std
    df[feature_cols] = x
    return df


# ============================================================
# Windowing
# ============================================================

def majority_label(labels: np.ndarray) -> int:
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def make_windows_for_subject_activity(
    df_sa: pd.DataFrame,
    feature_cols: List[int],
    label_map: Dict[int, int],
    window_size: int,
    stride: int,
    min_majority_ratio: float,
    subject_id: int,
) -> Tuple[List[np.ndarray], List[int], List[np.ndarray], List[int], List[int]]:
    """
    Create windows inside one subject-activity block.
    This avoids windows crossing activity boundaries.
    """
    x = df_sa[feature_cols].to_numpy(dtype=np.float32)
    raw_y = df_sa[1].to_numpy(dtype=np.int64)

    xs = []
    ys = []
    yseqs = []
    subjects = []
    activity_ids = []

    n = len(df_sa)
    if n < window_size:
        return xs, ys, yseqs, subjects, activity_ids

    for start in range(0, n - window_size + 1, stride):
        end = start + window_size

        xw = x[start:end]
        yw_raw = raw_y[start:end]

        main_activity = majority_label(yw_raw)
        ratio = float(np.mean(yw_raw == main_activity))

        if ratio < min_majority_ratio:
            continue

        y_compact = label_map[int(main_activity)]
        yseq = np.full((window_size,), y_compact, dtype=np.int64)

        xs.append(xw.astype(np.float32))
        ys.append(y_compact)
        yseqs.append(yseq)
        subjects.append(subject_id)
        activity_ids.append(int(main_activity))

    return xs, ys, yseqs, subjects, activity_ids


# ============================================================
# Transition / degradation mode
# ============================================================

def apply_sensor_degradation(
    X: np.ndarray,
    sensor_idx: Dict[str, List[int]],
    rng: np.random.Generator,
    p_full: float = 0.40,
    p_drop_each: float = 0.20,
    gaussian_noise_std: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply deterministic random sensor degradation per window.

    transition:
        0: full
        1: drop hand
        2: drop chest
        3: drop ankle
    """
    prob_sum = p_full + 3.0 * p_drop_each
    if abs(prob_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Invalid mode probabilities: p_full + 3*p_drop_each must be 1. "
            f"Got {prob_sum}."
        )

    N = X.shape[0]
    X_aug = X.copy()

    transition = rng.choice(
        np.array([0, 1, 2, 3], dtype=np.int64),
        size=N,
        p=np.array([p_full, p_drop_each, p_drop_each, p_drop_each], dtype=np.float64),
    )

    for i in range(N):
        if gaussian_noise_std > 0:
            noise = rng.normal(
                loc=0.0,
                scale=gaussian_noise_std,
                size=X_aug[i].shape,
            ).astype(np.float32)
            X_aug[i] += noise

        if transition[i] == 1:
            X_aug[i, :, sensor_idx["hand"]] = 0.0
        elif transition[i] == 2:
            X_aug[i, :, sensor_idx["chest"]] = 0.0
        elif transition[i] == 3:
            X_aug[i, :, sensor_idx["ankle"]] = 0.0

    return X_aug.astype(np.float32), transition.astype(np.int64)


def make_split(
    df: pd.DataFrame,
    feature_cols: List[int],
    label_map: Dict[int, int],
    window_size: int,
    stride: int,
    min_majority_ratio: float,
    sensor_idx: Dict[str, List[int]],
    seed: int,
    p_full: float,
    p_drop_each: float,
    gaussian_noise_std: float,
) -> Dict[str, np.ndarray]:
    xs = []
    ys = []
    yseqs = []
    subjects = []
    activity_ids = []

    for sid in sorted(df["subject"].unique()):
        df_s = df[df["subject"] == sid]

        for aid in sorted(df_s[1].astype(int).unique()):
            df_sa = df_s[df_s[1].astype(int) == aid]

            out = make_windows_for_subject_activity(
                df_sa=df_sa,
                feature_cols=feature_cols,
                label_map=label_map,
                window_size=window_size,
                stride=stride,
                min_majority_ratio=min_majority_ratio,
                subject_id=int(sid),
            )

            x_part, y_part, yseq_part, sub_part, aid_part = out

            xs.extend(x_part)
            ys.extend(y_part)
            yseqs.extend(yseq_part)
            subjects.extend(sub_part)
            activity_ids.extend(aid_part)

    if len(xs) == 0:
        raise RuntimeError("No windows created. Try smaller window_size or stride.")

    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    y_seq = np.stack(yseqs, axis=0).astype(np.int64)
    subject = np.asarray(subjects, dtype=np.int64)
    activity_id = np.asarray(activity_ids, dtype=np.int64)

    rng = np.random.default_rng(seed)

    X, transition = apply_sensor_degradation(
        X=X,
        sensor_idx=sensor_idx,
        rng=rng,
        p_full=p_full,
        p_drop_each=p_drop_each,
        gaussian_noise_std=gaussian_noise_std,
    )

    return {
        "X": X,
        "y": y,
        "y_seq": y_seq,
        "transition": transition,
        "subject": subject,
        "activity_id": activity_id,
    }


# ============================================================
# Unified saving
# ============================================================

def build_unified_dataset(
    train_split: Dict[str, np.ndarray],
    val_split: Dict[str, np.ndarray],
    test_split: Dict[str, np.ndarray],
    meta: Dict,
) -> Dict:
    """
    Convert internal split dicts into one unified dataset dict.

    Main keys are compatible with:

        data["X_train"]
        data["y_train"]
        data["transition_train"]

        data["X_test"]
        data["y_test"]
        data["transition_test"]
    """
    unified = {
        # Train
        "X_train": train_split["X"],
        "y_train": train_split["y"],
        "transition_train": train_split["transition"],
        "y_seq_train": train_split["y_seq"],
        "subject_train": train_split["subject"],
        "activity_id_train": train_split["activity_id"],

        # Validation
        "X_val": val_split["X"],
        "y_val": val_split["y"],
        "transition_val": val_split["transition"],
        "y_seq_val": val_split["y_seq"],
        "subject_val": val_split["subject"],
        "activity_id_val": val_split["activity_id"],

        # Test
        "X_test": test_split["X"],
        "y_test": test_split["y"],
        "transition_test": test_split["transition"],
        "y_seq_test": test_split["y_seq"],
        "subject_test": test_split["subject"],
        "activity_id_test": test_split["activity_id"],

        # Metadata
        "meta": meta,
    }

    return unified


def save_unified_pt(path: Path, dataset: Dict):
    obj = {}

    for k, v in dataset.items():
        if k == "meta":
            obj[k] = v
        else:
            obj[k] = torch.from_numpy(v)

    torch.save(obj, path)


def save_unified_npz(path: Path, dataset: Dict):
    obj = {}

    for k, v in dataset.items():
        if k == "meta":
            obj[k] = json.dumps(v, ensure_ascii=False)
        else:
            obj[k] = v

    np.savez_compressed(path, **obj)


# ============================================================
# Summary
# ============================================================

def print_split_summary(
    name: str,
    split: Dict[str, np.ndarray],
    compact_to_activity: Dict[int, int],
):
    print(f"\n[{name}]")
    print("X:", split["X"].shape)
    print("y:", split["y"].shape)
    print("transition:", split["transition"].shape)
    print("subjects:", sorted(np.unique(split["subject"]).tolist()))

    values, counts = np.unique(split["y"], return_counts=True)

    print("class distribution:")
    for v, c in zip(values, counts):
        aid = compact_to_activity[int(v)]
        print(
            f"  class {int(v):02d} | "
            f"activityID {aid:02d} | "
            f"{ACTIVITY_NAME[aid]:20s} | "
            f"{int(c)}"
        )

    transition_values, transition_counts = np.unique(
        split["transition"],
        return_counts=True,
    )

    transition_name = {
        0: "full",
        1: "drop_hand",
        2: "drop_chest",
        3: "drop_ankle",
    }

    print("transition distribution:")
    for m, c in zip(transition_values, transition_counts):
        print(f"  transition {int(m)} | {transition_name[int(m)]:10s} | {int(c)}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pamap2_root",
        type=str,
        default="data/PAMAP2/",
        help="Path to PAMAP2_Dataset folder. It should contain Protocol/subject101.dat etc.",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="data/processed",
        help="Output directory.",
    )

    parser.add_argument(
        "--out_name",
        type=str,
        default="pamap2_hard_context_39",
        help="Output filename without extension.",
    )

    parser.add_argument("--window_size", type=int, default=512)
    parser.add_argument("--stride_train", type=int, default=128)
    parser.add_argument("--stride_eval", type=int, default=128)
    parser.add_argument("--min_majority_ratio", type=float, default=0.95)

    parser.add_argument(
        "--remove_orientation",
        action="store_true",
        default=True,
        help="Remove orientation columns from each IMU block.",
    )

    parser.add_argument(
        "--keep_heart_rate",
        action="store_true",
        default=False,
        help=(
            "Keep the heart-rate channel and produce the legacy 40-channel "
            "archive. The paper's released experiments use 39 IMU-only "
            "channels, so this option is disabled by default."
        ),
    )

    parser.add_argument("--p_full", type=float, default=0.40)
    parser.add_argument("--p_drop_each", type=float, default=0.20)
    parser.add_argument("--gaussian_noise_std", type=float, default=0.03)

    parser.add_argument("--seed", type=int, default=42)


    parser.add_argument(
        "--save_npz",
        action="store_true",
        help="Save unified .npz file.",
    )

    args = parser.parse_args()

    root = Path(args.pamap2_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    args.save_npz = True

    train_subjects = DEFAULT_TRAIN_SUBJECTS
    val_subjects = DEFAULT_VAL_SUBJECTS
    test_subjects = DEFAULT_TEST_SUBJECTS

    feature_cols = get_feature_columns(
        remove_orientation=args.remove_orientation,
        keep_heart_rate=args.keep_heart_rate,
    )

    sensor_idx = get_sensor_feature_indices(feature_cols)

    activity_ids = HARD_ACTIVITY_IDS
    label_map = {aid: i for i, aid in enumerate(activity_ids)}
    compact_to_activity = {i: aid for aid, i in label_map.items()}

    print("Feature dimension:", len(feature_cols))
    print("Loading train subjects:", train_subjects)
    train_df = load_all_protocol(
        root=root,
        subjects=train_subjects,
        feature_cols=feature_cols,
        activity_ids=activity_ids,
    )

    print("Loading val subjects:", val_subjects)
    val_df = load_all_protocol(
        root=root,
        subjects=val_subjects,
        feature_cols=feature_cols,
        activity_ids=activity_ids,
    )

    print("Loading test subjects:", test_subjects)
    test_df = load_all_protocol(
        root=root,
        subjects=test_subjects,
        feature_cols=feature_cols,
        activity_ids=activity_ids,
    )

    mean, std = fit_standardizer(train_df, feature_cols)

    train_df = standardize_df(train_df, feature_cols, mean, std)
    val_df = standardize_df(val_df, feature_cols, mean, std)
    test_df = standardize_df(test_df, feature_cols, mean, std)

    train_split = make_split(
        df=train_df,
        feature_cols=feature_cols,
        label_map=label_map,
        window_size=args.window_size,
        stride=args.stride_train,
        min_majority_ratio=args.min_majority_ratio,
        sensor_idx=sensor_idx,
        seed=args.seed + 1,
        p_full=args.p_full,
        p_drop_each=args.p_drop_each,
        gaussian_noise_std=args.gaussian_noise_std,
    )

    val_split = make_split(
        df=val_df,
        feature_cols=feature_cols,
        label_map=label_map,
        window_size=args.window_size,
        stride=args.stride_eval,
        min_majority_ratio=args.min_majority_ratio,
        sensor_idx=sensor_idx,
        seed=args.seed + 2,
        p_full=args.p_full,
        p_drop_each=args.p_drop_each,
        gaussian_noise_std=args.gaussian_noise_std,
    )

    test_split = make_split(
        df=test_df,
        feature_cols=feature_cols,
        label_map=label_map,
        window_size=args.window_size,
        stride=args.stride_eval,
        min_majority_ratio=args.min_majority_ratio,
        sensor_idx=sensor_idx,
        seed=args.seed + 3,
        p_full=args.p_full,
        p_drop_each=args.p_drop_each,
        gaussian_noise_std=args.gaussian_noise_std,
    )

    meta = {
        "dataset_name": "PAMAP2-Hard-Context-Unified",
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "activity_ids": activity_ids,
        "activity_names": {
            str(aid): ACTIVITY_NAME[aid]
            for aid in activity_ids
        },
        "label_map": {
            str(k): int(v)
            for k, v in label_map.items()
        },
        "compact_to_activity": {
            str(k): int(v)
            for k, v in compact_to_activity.items()
        },
        "feature_cols_0_based": feature_cols,
        "input_dim": len(feature_cols),
        "num_classes": len(activity_ids),
        "num_transitions": 4,
        "sensor_feature_indices": sensor_idx,
        "window_size": args.window_size,
        "stride_train": args.stride_train,
        "stride_eval": args.stride_eval,
        "min_majority_ratio": args.min_majority_ratio,
        "remove_orientation": args.remove_orientation,
        "keep_heart_rate": args.keep_heart_rate,
        "p_full": args.p_full,
        "p_drop_each": args.p_drop_each,
        "gaussian_noise_std": args.gaussian_noise_std,
        "transition_definition": {
            "0": "full sensor",
            "1": "drop hand IMU",
            "2": "drop chest IMU",
            "3": "drop ankle IMU",
        },
        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "fit_on": "train split only",
        },
    }

    print_split_summary("train", train_split, compact_to_activity)
    print_split_summary("val", val_split, compact_to_activity)
    print_split_summary("test", test_split, compact_to_activity)

    dataset = build_unified_dataset(
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        meta=meta,
    )

    meta_path = out_dir / f"{args.out_name}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)



    npz_path = out_dir / f"{args.out_name}.npz"
    save_unified_npz(npz_path, dataset)
    print(f"Saved unified .npz to: {npz_path.resolve()}")

    print(f"Saved meta to: {meta_path.resolve()}")


if __name__ == "__main__":
    main()
