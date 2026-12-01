"""NumPy forward pass for the trunk plus optional extension (branch, novelty gate, calibration).

NumPy only: shared by the prediction process, evaluation and the training feature pipeline.
"""
from __future__ import annotations

import numpy as np

from .types import ModelState

DERIVED = ("arcsinh", "abs", "square")


def trunk_input(state: ModelState, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(state.meta["paths"]) or not np.all(np.isfinite(x)):
        raise ValueError("invalid feature matrix")
    return np.clip((x - state.mean) / state.scale, -10, 10)


def _derived_raw(name: str, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    if name == "arcsinh":
        return np.arcsinh(x)
    if name == "abs":
        return np.abs(z)
    if name == "square":
        return z * z
    raise ValueError(f"unknown derived feature {name!r}; supported: {DERIVED}")


def derived_raw(name: str, x: np.ndarray, branch_mean: np.ndarray, branch_scale: np.ndarray) -> np.ndarray:
    z = np.clip((x - branch_mean) / branch_scale, -10, 10)
    return _derived_raw(name, x, z)


def regime_assign(fixed: dict, x: np.ndarray, columns: list[int]) -> np.ndarray:
    v = (x[:, columns] - fixed["regime_mean"]) / fixed["regime_scale"]
    centers = fixed["regime_centers"]
    distance = ((v[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distance.argmin(axis=1)


def branch_features(extension: dict, x: np.ndarray) -> np.ndarray:
    """Branch input: arcsinh of branch-standardized x, derived features, arcsinh(x / c) of skewed columns, regime one-hot."""
    spec, fixed = extension["spec"]["branch"], extension["fixed"]
    standardized = (x - fixed["branch_mean"]) / fixed["branch_scale"]
    parts = [np.arcsinh(standardized)]
    clipped = np.clip(standardized, -10, 10)
    for name in spec["derived"]:
        raw = _derived_raw(name, x, clipped)
        parts.append(np.clip((raw - fixed[f"branch_derived_{name}_mean"]) / fixed[f"branch_derived_{name}_scale"], -10, 10))
    if spec.get("derived_columns"):
        parts.append(np.arcsinh(x[:, spec["derived_columns"]] / fixed["branch_columns_c"]))
    if spec.get("regime_columns"):
        assigned = regime_assign(fixed, x, spec["regime_columns"])
        parts.append(np.eye(spec["n_regimes"])[assigned])
    return np.concatenate(parts, axis=1)


def novelty_distance(extension: dict, x: np.ndarray) -> np.ndarray:
    fixed = extension["fixed"]
    z = np.clip((x - fixed["branch_old_mean"]) / fixed["branch_old_scale"], -10, 10)
    return np.sqrt(np.mean(z * z, axis=1))


def _sigmoid(v):
    return 0.5 * (1.0 + np.tanh(0.5 * v))


def calibrate(params: dict, fixed: dict, o: np.ndarray) -> np.ndarray:
    """Monotone piecewise-linear map with linear extrapolation; identity at offset 0, log-slopes 0."""
    knots = fixed["calib_knots"]
    slopes = np.exp(params["calib_logslope"])
    v0 = knots[0] + params["calib_offset"][0]
    values = np.concatenate([[v0], v0 + np.cumsum(np.diff(knots) * slopes)])
    seg = np.clip(np.searchsorted(knots, o, side="right") - 1, 0, len(slopes) - 1)
    return values[seg] + slopes[seg] * (o - knots[seg])


def raw_output(state: ModelState, x: np.ndarray, *, z: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (trunk hidden activations, pre-calibration output) in model units."""
    x = np.asarray(x, dtype=np.float64)
    z = trunk_input(state, x) if z is None else z
    p = state.trunk
    hidden = np.tanh(z @ p["w1"] + p["b1"])
    out = hidden @ p["w2"] + p["b2"]
    ext = state.extension
    if ext is not None and ext["spec"].get("branch"):
        e = ext["params"]
        g = np.tanh(branch_features(ext, x) @ e["branch_w1"] + e["branch_b1"]) @ e["branch_w2"] + e["branch_b2"]
        if ext["spec"]["branch"].get("novelty_gate"):
            gate = _sigmoid(np.exp(e["branch_gate_loga"][0]) * (novelty_distance(ext, x) - e["branch_gate_c"][0]))
            g = g * gate[:, None]
        out = out + g
    if ext is not None and ext["spec"].get("tree"):
        from . import addon_tree                      # additive tree ensemble; contributes exactly 0 when empty
        out = out + addon_tree.output(ext, x, out)    # `out` lets the extension bound the total output
    return hidden, out


def model_output(state: ModelState, x: np.ndarray) -> np.ndarray:
    """Logits (classification) or normalized regression output, after calibration."""
    _, out = raw_output(state, x)
    ext = state.extension
    if ext is not None and ext["spec"].get("calibration"):
        out = calibrate(ext["params"], ext["fixed"], out[:, 0])[:, None]
    return out


def predict(state: ModelState, x: np.ndarray) -> np.ndarray:
    """Classification: probabilities (n, k). Regression: original unit, clipped at zero."""
    out = model_output(state, x)
    if state.meta["task"] == "classification":
        out = out - out.max(axis=1, keepdims=True)
        result = np.exp(out)
        result = result / result.sum(axis=1, keepdims=True)
        if state.extension is not None and state.extension["spec"].get("view"):
            from . import addon_view                  # probability heads; identity when every coefficient is 0
            result = addon_view.apply(state.extension, np.asarray(x, dtype=np.float64), result)
        return result
    return np.maximum(0, out[:, 0] * state.meta["target_scale"] + state.meta["target_mean"])
