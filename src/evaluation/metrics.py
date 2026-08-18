"""Evaluation metrics for classification and regression."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(
    y_true: Sequence, y_pred: Sequence, labels: Sequence[str]
) -> dict:
    """Accuracy, precision/recall/F1 (macro and per-class), confusion matrix."""
    y_true = list(y_true)
    y_pred = list(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels,
                                                average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels,
                                           average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
    }


def regression_metrics(y_true: Sequence, y_pred: Sequence) -> dict:
    """MAE, RMSE, R2 and (where safe) MAPE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[valid], y_pred[valid]
    if len(y_true) == 0:
        return {"mae": float("nan"), "rmse": float("nan"),
                "r2": float("nan"), "mape": float("nan"), "n": 0}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    denom = np.abs(y_true)
    denom = np.where(denom == 0, np.nan, denom)
    mape = float(np.mean(np.abs(y_true - y_pred) / denom)) if np.isfinite(
        (y_true - y_pred) / denom
    ).all() else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape, "n": int(len(y_true))}
