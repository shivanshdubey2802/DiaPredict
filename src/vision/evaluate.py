"""Held-out evaluation metrics for 5-class diabetic retinopathy severity grading."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import DR_CLASSES


def compute_vision_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute Accuracy, Macro Precision/Recall/F1, Quadratic Weighted Kappa,
    per-class metrics, 5x5 confusion matrix, and OvR ROC-AUC on held-out test data."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = np.argmax(y_proba, axis=1)
    labels = list(DR_CLASSES.keys())

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class_prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    support = np.bincount(y_true, minlength=len(labels))

    try:
        ovr_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", labels=labels))
    except ValueError:
        ovr_auc = None

    per_class_auc: dict[int, float | None] = {}
    for idx, c in enumerate(labels):
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() > 0 and (1 - y_bin).sum() > 0:
            try:
                per_class_auc[c] = float(roc_auc_score(y_bin, y_proba[:, idx]))
            except ValueError:
                per_class_auc[c] = None
        else:
            per_class_auc[c] = None

    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "ovr_roc_auc": ovr_auc,
        "confusion_matrix": cm.tolist(),
        "per_class": [
            {
                "class_id": int(c),
                "class_name": DR_CLASSES[c],
                "support": int(support[c]),
                "precision": float(per_class_prec[c]),
                "recall": float(per_class_rec[c]),
                "f1": float(per_class_f1[c]),
                "roc_auc": per_class_auc[c],
            }
            for c in labels
        ],
    }
