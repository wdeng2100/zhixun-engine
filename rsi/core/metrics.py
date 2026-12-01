"""Evaluation metrics (same formulas as the official `baselines/train.py`). NumPy only."""
from __future__ import annotations

import numpy as np

from . import forward
from .types import Dataset, ModelState, TaskInfo


def classification_metrics(probabilities: np.ndarray, expected: np.ndarray) -> dict:
    """Rows whose probabilities are not all finite get label -1: always wrong, and counted as a class of their own
    with F1 0 (argmax of a NaN row would silently say class 0); ``nonfinite_rows`` reports them when there are any."""
    probabilities = np.asarray(probabilities)
    labels = probabilities.argmax(axis=1)
    bad = ~np.all(np.isfinite(probabilities), axis=1) if probabilities.ndim == 2 else np.zeros(len(labels), bool)
    if bad.any():
        labels = np.where(bad, -1, labels)
    observed = sorted(set(expected.tolist()) | set(labels.tolist()))
    f1 = [2 * np.sum((labels == c) & (expected == c)) / (np.sum(labels == c) + np.sum(expected == c)) for c in observed]
    out = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1)),
           "per_row_error": (labels != expected).astype(np.float64), "predicted": labels}
    if bad.any():
        out["nonfinite_rows"] = int(bad.sum())
    return out


def regression_metrics(predicted: np.ndarray, expected: np.ndarray) -> dict:
    error = predicted - expected
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "per_row_error": np.abs(error), "signed_error": error}


def metric_value(kind: str, prediction: np.ndarray, expected: np.ndarray, metric: str) -> float:
    values = classification_metrics(prediction, expected) if kind == "classification" else regression_metrics(prediction, expected)
    if metric not in values:
        raise ValueError(f"metric {metric!r} is not available for {kind}")
    return values[metric]


def evaluate(model, data: Dataset, task: TaskInfo, mask: np.ndarray | None = None) -> dict:
    """Evaluate a ModelState or Predictor.

    Returns {"metric": primary value, "n": rows, the auxiliary metrics, "per_row_error": array}; per-row
    error is 0/1 misclassification for classification and absolute error (original unit) for regression.
    Rows outside `mask` are skipped; an empty selection gives None metrics and an empty error array.
    """
    x, y = data.x, data.y
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype == bool and mask.shape != (len(y),):
            raise ValueError("mask length mismatch")
        x, y = x[mask], y[mask]
    names = ("macro_f1", "accuracy") if task.kind == "classification" else ("rmse", "mae")
    if len(y) == 0:
        return {"metric": None, "n": 0, **{k: None for k in names}, "per_row_error": np.zeros(0)}
    prediction = forward.predict(model, x) if isinstance(model, ModelState) else model.predict_x(x)
    values = classification_metrics(prediction, y) if task.kind == "classification" else regression_metrics(prediction, y)
    if task.metric not in values:
        raise ValueError(f"metric {task.metric!r} is not available for {task.kind}")
    result = {"metric": values[task.metric], "n": int(len(y)), **{k: values[k] for k in names},
              "per_row_error": values["per_row_error"]}
    bad = values.get("nonfinite_rows") if task.kind == "classification" else int(np.sum(~np.isfinite(prediction)))
    if bad:
        result["nonfinite_rows"] = int(bad)           # rsi.strategy.race.measure: such a candidate does not qualify
    if task.kind == "regression":
        result["signed_error"] = values["signed_error"]
    return result
