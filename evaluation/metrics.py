"""Recognition metrics with explicit Macro-F1 conventions."""

import numpy as np


def per_class_metrics(y_true, y_pred, labels):
    rows = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = float(tp) / float(tp + fp) if tp + fp else 0.0
        recall = float(tp) / float(tp + fn) if tp + fn else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        rows.append(
            {
                "activity_id": int(label),
                "support": int(np.sum(y_true == label)),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def recognition_metrics(y_true, y_pred, transition, num_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    transition = np.asarray(transition).astype(bool)
    present = sorted(np.unique(y_true).astype(int).tolist())
    present_rows = per_class_metrics(y_true, y_pred, present)
    fixed_rows = per_class_metrics(y_true, y_pred, range(num_classes))
    degraded = transition
    clean = ~degraded
    return {
        "samples": int(len(y_true)),
        "classes_present": int(len(present)),
        "acc_pct": 100.0 * float(np.mean(y_true == y_pred)),
        "macro_f1_present_pct": 100.0 * float(
            np.mean([row["f1"] for row in present_rows])
        ),
        "macro_f1_fixed12_pct": 100.0 * float(
            np.mean([row["f1"] for row in fixed_rows])
        ),
        "d_acc_pct": (
            100.0 * float(np.mean(y_true[degraded] == y_pred[degraded]))
            if degraded.any() else None
        ),
        "clean_acc_pct": (
            100.0 * float(np.mean(y_true[clean] == y_pred[clean]))
            if clean.any() else None
        ),
    }, present_rows


def confusion_matrix(y_true, y_pred, num_classes=12):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix
