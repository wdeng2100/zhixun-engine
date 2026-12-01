"""Post-training operations that plug into ``TrainPlan.post`` by name.

A post operation receives the trained state and returns a new state plus a record for the training history:

    fn(state, fit, weight, val, op, context) -> (state, record)

``fit`` are the training rows the network was fitted on, ``weight`` their row weights, ``val`` the validation rows
(selection only: nothing is fitted on them), ``op`` the plan's dict and ``context`` {"parent": the round's parent
state, "train": all training rows}. ``register`` adds an operation; ``OPS`` lists the built-in ones. Modules that
bring an operation of their own are imported on first use through ``LAZY`` (name -> module path).

Built-in here: ``output_affine`` (regression). The prediction becomes a * prediction + b in the original unit and
the pair is folded into the output layer, so the result is still the official network. (a, b) come from a fixed
grid and are picked on the validation objects that have no training row (objects.probe), by the mean over those
objects of RMSE(candidate) / RMSE(parent): every object counts the same, as every stage does on the platform.
An optional ``parent_gain`` (set by the tool in rounds with new validation rows, threshold affine_keep_gain) also
requires that mean to be at most 1 - parent_gain: the decision table measures the candidate on the same probe
objects the pair was picked on, so a re-pick that beats the parent by only a few percent is not taken and the
trained output (which carries the parent's own folded pair) stays.
"""
from __future__ import annotations

import importlib

import numpy as np

from . import forward
from .checkpoint import clone_state
from .types import Dataset, ModelState

OPS: dict = {}
LAZY = {"tree_residual": "rsi.core.addon_tree", "output_shift": "rsi.core.addon_tree", "view_heads": "rsi.core.addon_view"}


def register(name: str, fn, check=None) -> None:
    OPS[name] = {"fn": fn, "check": check}


def known(name) -> bool:
    if name in OPS:
        return True
    module = LAZY.get(name)
    if module is None:
        return False
    try:
        importlib.import_module(module)
    except ImportError:
        return False
    return name in OPS


def check(op: dict, task: str) -> None:
    """Raise ValueError when a registered operation's dict is unusable for this task."""
    entry = OPS[op["op"]]
    if entry["check"] is not None:
        entry["check"](op, task)


def run(state: ModelState, fit: Dataset, weight, val, op: dict, context: dict):
    return OPS[op["op"]]["fn"](state, fit, weight, val, op, context)


# ------------------------------------------------------------------------------------------ output_affine

AFFINE_SCALES = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
AFFINE_SHIFT_STEPS = 60          # shifts per scale, spread over the training label range
AFFINE_MIN_GAIN = 0.05           # the best pair must beat the identity by this much, else nothing changes
AFFINE_WORST_CAP = 1.35          # no single object may end above this multiple of its parent loss


def _object_index(val: Dataset, train: Dataset, min_rows: int = 5):
    """(row indices per validation object without a training row, their names); empty without object structure."""
    from rsi.strategy.objects import object_keys
    keys = object_keys(val.ids)
    distinct = sorted(set(keys.tolist()))
    if len(distinct) >= max(2, int(0.5 * len(keys))):
        return [], []
    seen = set(object_keys(train.ids).tolist())
    names = [k for k in distinct if k not in seen and int(np.sum(keys == k)) >= min_rows]
    return [np.flatnonzero(keys == k) for k in names], names


def _raw_prediction(state: ModelState, x: np.ndarray) -> np.ndarray:
    """Regression prediction in the original unit before the clip at zero."""
    out = forward.model_output(state, x)[:, 0]
    return out * state.meta["target_scale"] + state.meta["target_mean"]


def _check_affine(op: dict, task: str) -> None:
    if task != "regression":
        raise ValueError("output_affine is defined for regression only")


def output_affine(state: ModelState, fit: Dataset, weight, val, op: dict, context: dict):
    record = {"post": "output_affine", "applied": False}
    ext = state.extension
    if ext is not None and (ext["spec"].get("calibration") or ext["spec"].get("tree")):
        record["why"] = "not defined together with a calibration or tree extension"
        return state, record
    if val is None or len(val.y) == 0:
        record["why"] = "no validation rows to pick the pair on"
        return state, record
    groups, names = _object_index(val, context["train"])
    if not groups:
        record["why"] = "no validation object without training rows"
        return state, record
    y = np.asarray(val.y, dtype=np.float64)
    raw = _raw_prediction(state, val.x)
    parent = np.maximum(0.0, _raw_prediction(context["parent"], val.x))
    base = np.array([np.sqrt(np.mean((parent[g] - y[g]) ** 2)) for g in groups])
    base = np.maximum(base, 1e-9)
    labels = np.asarray(context["train"].y, dtype=np.float64)
    low, high = float(np.min(labels)), float(np.max(labels))
    span = max(high - low, 1e-9)
    scales = [float(a) for a in op.get("scales", AFFINE_SCALES)]
    steps = int(op.get("shift_steps", AFFINE_SHIFT_STEPS))
    shifts = np.linspace(-span, span, 2 * steps + 1)
    worst_cap = float(op.get("worst_cap", AFFINE_WORST_CAP))

    def score(a: float, b: float):
        pred = np.maximum(0.0, a * raw + b)
        ratio = np.array([np.sqrt(np.mean((pred[g] - y[g]) ** 2)) for g in groups]) / base
        return float(ratio.mean()), float(ratio.max()), ratio

    identity = score(1.0, 0.0)
    best = (identity[0], 1.0, 0.0, identity)
    for a in scales:
        for b in shifts:
            mean, worst, ratio = score(a, float(b))
            if worst <= worst_cap and mean < best[0] - 1e-12:
                best = (mean, a, float(b), (mean, worst, ratio))
    mean, a, b, detail = best
    record.update(objects=len(groups), identity_ratio=round(identity[0], 6), ratio=round(mean, 6),
                  worst=round(detail[1], 6), scale=a, shift=round(b, 6),
                  per_object={n: round(float(r), 4) for n, r in zip(names, detail[2])} if len(names) <= 8 else None,
                  selected_by="validation objects without training rows", grid=len(scales) * len(shifts))
    if (a == 1.0 and b == 0.0) or mean > identity[0] - float(op.get("min_gain", AFFINE_MIN_GAIN)):
        record["why"] = "no pair beats the unchanged output by the required margin"
        record.update(scale=1.0, shift=0.0)
        return state, record
    if op.get("parent_gain") is not None:
        need = float(op["parent_gain"])
        record["parent_gain"] = need
        if mean > 1.0 - need + 1e-12:
            record["why"] = (f"the pair beats the parent on the probe objects by less than {need:.1%} (ratio "
                             f"{mean:.4f}); the trained output with the parent's pair is kept")
            record.update(picked={"scale": a, "shift": round(b, 6)}, scale=1.0, shift=0.0)
            return state, record
    # prediction' = a * (out * ts + tm) + b  =>  out' = a * out + (a * tm + b - tm) / ts
    ts, tm = float(state.meta["target_scale"]), float(state.meta["target_mean"])
    result = clone_state(state)
    result.trunk["w2"] = result.trunk["w2"] * a
    result.trunk["b2"] = result.trunk["b2"] * a + (a * tm + b - tm) / ts
    if result.extension is not None and result.extension["spec"].get("branch"):
        for name in ("branch_w2", "branch_b2"):
            result.extension["params"][name] = result.extension["params"][name] * a
    record["applied"] = True
    return result, record


register("output_affine", output_affine, _check_affine)
