"""Access to the training core and the toolbox, plus shared metric helpers.

The strategy layer only talks to rsi.core and rsi.tools through this module so tests
can swap in small fakes (``use(core=..., tools=...)``).
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

_OVERRIDE: dict = {}


def use(core=None, tools=None) -> None:
    """Replace the core and/or toolbox modules (tests). ``use()`` restores the real ones."""
    _OVERRIDE.clear()
    if core is not None:
        _OVERRIDE["core"] = core
    if tools is not None:
        _OVERRIDE["tools"] = tools


class _CoreShim:
    """rsi.core with a fallback to its submodules while the package exports are being filled in."""
    _WHERE = {"task_info": "data", "load_rows": "data", "load_model": "checkpoint", "train": "training",
              "export": "export", "Predictor": "predictor", "evaluate": "metrics", "predict_state": "forward:predict"}

    def __getattr__(self, name):
        import importlib
        import rsi.core as module
        if hasattr(module, name):
            return getattr(module, name)
        where = self._WHERE.get(name)
        if where is None:
            raise AttributeError(name)
        sub, _, attr = where.partition(":")
        return getattr(importlib.import_module("rsi.core." + sub), attr or name)


_SHIM = _CoreShim()


def core():
    if "core" in _OVERRIDE:
        return _OVERRIDE["core"]
    return _SHIM


def tools():
    if "tools" in _OVERRIDE:
        return _OVERRIDE["tools"]
    import rsi.tools as module
    return module


# ---------------------------------------------------------------- thresholds

DEFAULT_THRESHOLDS = {
    "drift_ratio": 1.5, "stage_worsen_ratio": 1.5, "mild_old_tolerance": 0.02, "jump_old_cap": 2.0,
    "jump_new_gain": 0.2, "evidence_strong": 30, "evidence_medium": 10, "max_submit": 2,
    "platform_rel_tol": 1e-3, "platform_abs_tol": 1e-6, "holdout_fraction": 0.25, "holdout_min_rows": 4,
    "round_budget_s": 240, "reserve_s": 45, "weak_gain": 0.005, "max_experiments": 2, "large_new_gain": 0.5, "novelty_ratio": 1.5,
    "weak_shrink": True, "shrink_alphas": [0.25, 0.5, 0.75, 1.0], "shrink_evidence": ["weak"], "mild_rank": "all", "mild_old_rule": "cap", "mild_tradeoff_k": 1.0,
    "jump_rule": "gain", "jump_tradeoff_k": 1.0, "tool_margin": 0.0,
    "new_focus": False, "new_focus_tool": "replay_mix", "new_focus_param": 0.3, "new_focus_max_share": 0.15,
    "new_focus_variants": None,
    "prompt_chars": 2000, "plan_tokens": 400, "choose_tokens": 300, "confirm_tokens": 120,
    "code_tokens": 900, "code_prompt_chars": 2600, "max_new_tools": 2, "new_tool_timeout_s": 90, "new_tool_memory_mb": 1024, "new_tool_max_chars": 4000,
}


def thresholds(path: Path | None = None) -> dict:
    """Thresholds from configs/rsi/thresholds.json (built-in initial values for missing keys), then the keys of
    the JSON file named by the environment variable RSI_THRESHOLDS on top (calibration runs only)."""
    import os
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "configs" / "rsi" / "thresholds.json"
    values = dict(DEFAULT_THRESHOLDS)
    try:
        values.update(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    override = os.environ.get("RSI_THRESHOLDS")
    if override:
        raw = Path(override).read_bytes()  # a named override that cannot be read is an error, not a silent default
        changes = json.loads(raw.decode("utf-8"))
        if not isinstance(changes, dict):
            raise ValueError("RSI_THRESHOLDS must name a JSON object")
        values.update(changes)
        import hashlib
        values["_override"] = {"path": str(override), "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
                               "keys": sorted(changes)}
    return values


# ---------------------------------------------------------------- data helpers

def subset(data, mask):
    """Rows of a Dataset selected by a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    return replace(data, x=data.x[mask], y=data.y[mask], ids=[i for i, m in zip(data.ids, mask) if m],
                   new=np.asarray(data.new)[mask], group=np.asarray(data.group)[mask])


def evaluate(model, data, task, mask=None) -> dict | None:
    """rsi.core.evaluate on the rows in mask; None when no row is selected."""
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return None
    return core().evaluate(model, data, task, mask=mask)


def finite(value) -> bool:
    return isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and math.isfinite(float(value))


def error_of(result: dict | None, task) -> float | None:
    """Error measure for drift ratios and old-row limits: error rate (classification) or RMSE (regression).

    Uses the named metric when the core reports it, else the per-row errors
    (classification: 0/1 per row; regression: absolute error per row).
    """
    if not result:
        return None
    if task.kind == "classification":
        if finite(result.get("error_rate")):
            return float(result["error_rate"])
        if finite(result.get("accuracy")):
            return 1.0 - float(result["accuracy"])
        rows = result.get("per_row_error")
        return float(np.mean(rows)) if rows is not None and len(rows) else None
    if finite(result.get("rmse")):
        return float(result["rmse"])
    rows = result.get("per_row_error")
    return float(np.sqrt(np.mean(np.square(rows)))) if rows is not None and len(rows) else None


def metric_of(result: dict | None) -> float | None:
    if not result or not finite(result.get("metric")):
        return None
    return float(result["metric"])


def loss_of(result: dict | None, task) -> float | None:
    """Primary metric oriented so that lower is better."""
    value = metric_of(result)
    if value is None:
        return None
    return -value if task.higher_is_better else value


def compact(result: dict | None) -> dict | None:
    """Scalar fields of an evaluation result (no per-row arrays) for records and prompts."""
    if not result:
        return None
    return {k: round(float(v), 6) for k, v in result.items() if finite(v)}


def per_row(result: dict | None):
    if not result or result.get("per_row_error") is None:
        return None
    return np.asarray(result["per_row_error"], dtype=float)


def rel(new: float | None, old: float | None) -> float | None:
    """Relative change (new - old) / |old|."""
    if new is None or old is None:
        return None
    if abs(old) < 1e-12:
        return 0.0 if abs(new) < 1e-12 else math.copysign(math.inf, new - old)
    return (new - old) / abs(old)


def predict(model, x):
    """Raw predictions (classification probabilities, regression values) of a ModelState or Predictor."""
    if hasattr(model, "predict_x"):
        return model.predict_x(x)
    try:
        fn = core().predict_state
    except (AttributeError, ImportError):
        return None
    return fn(model, x)
