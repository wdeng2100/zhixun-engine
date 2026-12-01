"""Weight-space operations and output-preserving structure changes. NumPy (+ SciPy for one solver)."""
from __future__ import annotations

import copy
import math

import numpy as np

from . import forward
from .checkpoint import (MAX_HIDDEN, MAX_PARAMETERS, PARAMETERS, clone_state, extension_parameter_count,
                         finalize_extension_spec, validate_state, EXTENSION_FORMAT)
from .types import BranchSpec, Dataset, ModelState

CALIBRATION_SEGMENTS = 8
MAX_REGIMES = 8
REGIME_INERTIA_RATIO = 0.02


def _robust_scale(values: np.ndarray) -> np.ndarray:
    scale = values.std(axis=0)
    scale = np.where(np.isfinite(scale) & (scale >= 1e-12), scale, 1.0)
    return scale


def _median_magnitude(values: np.ndarray) -> np.ndarray:
    """Per-column median |x|; a zero median falls back to mean |x|, then to 1."""
    magnitude = np.abs(values)
    c = np.median(magnitude, axis=0)
    fallback = magnitude.mean(axis=0)
    c = np.where(c > 1e-12, c, np.where(fallback > 1e-12, fallback, 1.0))
    return c.astype(np.float64)


def _output_size(meta: dict) -> int:
    return len(meta["classes"]) if meta["task"] == "classification" else 1


def _empty_extension(meta: dict) -> dict:
    return {"spec": {"format": EXTENSION_FORMAT, "task": meta["task"], "branch": None, "calibration": None,
                     "widen": None},
            "params": {}, "adam_first": {}, "adam_second": {}, "fixed": {}}


def _add_param(ext: dict, name: str, value: np.ndarray) -> None:
    value = np.asarray(value, dtype=np.float64)
    ext["params"][name] = value
    ext["adam_first"][name] = np.zeros_like(value)
    ext["adam_second"][name] = np.zeros_like(value)


def _check_total(state: ModelState) -> None:
    total = state.meta["parameter_count"] + extension_parameter_count(state.extension)
    if total >= MAX_PARAMETERS:
        raise ValueError(f"trunk plus extension parameters must stay below {MAX_PARAMETERS} (got {total})")


# ---------------------------------------------------------------- widen

def widen(state: ModelState, extra: int, seed: int) -> ModelState:
    """Add `extra` trunk hidden units with random input weights and zero output weights.

    Output is preserved exactly (new units feed the output with weight 0). Adam moments of the new
    entries start at 0. metadata hidden and parameter_count are updated; hidden must stay <= 128.
    """
    if type(extra) is not int or extra < 0:
        raise ValueError("widen extra must be a nonnegative integer")
    result = clone_state(state)
    if extra == 0:
        return result
    meta = result.meta
    d, hidden = len(meta["paths"]), meta["hidden"]
    if hidden + extra > MAX_HIDDEN:
        raise ValueError(f"hidden width {hidden + extra} exceeds {MAX_HIDDEN}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), meta["steps"], hidden]))
    out = _output_size(meta)
    new = {"w1": rng.normal(0, math.sqrt(1 / d), (d, extra)), "b1": np.zeros(extra), "w2": np.zeros((extra, out))}
    axes = {"w1": 1, "b1": 0, "w2": 0}
    for name, axis in axes.items():
        result.trunk[name] = np.concatenate([result.trunk[name], new[name]], axis=axis)
        for group in (result.adam_first, result.adam_second):
            group[name] = np.concatenate([group[name], np.zeros_like(new[name])], axis=axis)
    meta["hidden"] = hidden + extra
    meta["parameter_count"] = int(sum(v.size for v in result.trunk.values()))
    if result.extension is not None:
        record = result.extension["spec"].get("widen") or {"parent_hidden": hidden, "added": 0}
        record["added"] += extra
        result.extension["spec"]["widen"] = record
    validate_state(result)
    return result


# ---------------------------------------------------------------- branch

def _kmeans(v: np.ndarray, k: int, rng: np.random.Generator, iterations: int = 50) -> tuple[np.ndarray, float]:
    n = len(v)
    centers = [v[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((v[:, None, :] - np.asarray(centers)[None]) ** 2).sum(axis=2), axis=1)
        if d2.sum() <= 0:
            break
        centers.append(v[rng.choice(n, p=d2 / d2.sum())])
    centers = np.asarray(centers, dtype=np.float64)
    for _ in range(iterations):
        assign = ((v[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        updated = np.array([v[assign == j].mean(axis=0) if np.any(assign == j) else centers[j] for j in range(len(centers))])
        if np.allclose(updated, centers):
            centers = updated
            break
        centers = updated
    inertia = float(((v - centers[((v[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)]) ** 2).sum())
    return centers, inertia


def fit_regimes(x: np.ndarray, columns: list[int], seed: int) -> dict:
    """Cluster training rows on the regime columns; k is the smallest count explaining 98% of variance."""
    values = x[:, columns]
    mean, scale = values.mean(axis=0), _robust_scale(values)
    v = (values - mean) / scale
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), len(columns)]))
    if len(v) > 20000:
        v = v[rng.choice(len(v), 20000, replace=False)]
    distinct = len(np.unique(np.round(v, 9), axis=0))
    max_k = max(1, min(MAX_REGIMES, distinct))
    best, base = None, None
    for k in range(1, max_k + 1):
        centers, inertia = _kmeans(v, k, rng)
        if base is None:
            base = inertia
        best = centers
        if base <= 0 or inertia / base < REGIME_INERTIA_RATIO:
            break
    order = np.lexsort(best.T[::-1])  # deterministic cluster order
    return {"regime_mean": mean, "regime_scale": scale, "regime_centers": best[order]}


# Unified operating-regime rule (rsi-4 item 2.1; scripts/experiments/c_regimes.py). Generic: no column index or
# dataset name. Shared by the check-up (rsi.strategy.diagnose), the tool analyzers (rsi.tools.analyzers) and the
# branch regime fit below (BranchSpec.regime_cells).
REGIME_GAP = 0.05        # a level boundary is a sorted-value gap of at least this share of the 0.5-99.5 % range
REGIME_MIN_SHARE = 0.01  # a level (and a regime cell) holds at least this share of the rows
REGIME_TIGHT = 0.05      # pooled within-level SD at most this share of the column SD
REGIME_PURITY = 0.99     # consensus: a level column's partition coarsens another one's at this purity
REGIME_COVER = 0.95      # the regime cells cover at least this share of the rows


def level_labels(col: np.ndarray, max_levels: int = 8) -> np.ndarray | None:
    """Level index per row (-1 for rows in tiny segments), or None when the column is not a tight level column:
    2..max_levels levels covering at least 98 % of the rows with pooled within-level SD <= REGIME_TIGHT of the SD."""
    col = np.asarray(col, dtype=np.float64)
    n = len(col)
    sd = col.std() if n else 0.0
    if n < 20 or not np.isfinite(sd) or sd <= 0:
        return None
    order = np.argsort(col, kind="stable")
    s = col[order]
    lo, hi = np.percentile(col, [0.5, 99.5])
    rng = hi - lo if hi > lo else s[-1] - s[0]
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(s) >= REGIME_GAP * rng) + 1, [n]])
    sizes = np.diff(bounds)
    keep = sizes >= max(2, REGIME_MIN_SHARE * n)
    if not 2 <= keep.sum() <= max_levels or sizes[keep].sum() < 0.98 * n:
        return None
    within = sum(((s[bounds[i]:bounds[i + 1]] - s[bounds[i]:bounds[i + 1]].mean()) ** 2).sum()
                 for i in range(len(sizes)) if keep[i])
    if np.sqrt(within / sizes[keep].sum()) > REGIME_TIGHT * sd:
        return None
    labels = np.full(n, -1, dtype=np.int64)
    for lab, i in enumerate(np.flatnonzero(keep)):
        labels[order[bounds[i]:bounds[i + 1]]] = lab
    return labels


def _coarsening(a: np.ndarray, b: np.ndarray) -> float:
    """Share of rows whose a-level is the majority a-level of their b-level (1.0: a is a function of b)."""
    ok = (a >= 0) & (b >= 0)
    if not ok.any():
        return 0.0
    a, b = a[ok], b[ok]
    return sum(int(np.bincount(a[b == v]).max()) for v in np.unique(b)) / len(a)


def joint_cells(label_list: list) -> dict | None:
    """Regimes = joint level cells holding >= REGIME_MIN_SHARE of the rows; valid with 2..MAX_REGIMES cells
    covering >= REGIME_COVER of the rows. {"regime": per-row index (-1 outside), "shares": [...]} or None."""
    m = np.stack(label_list, axis=1)
    n = len(m)
    valid = (m >= 0).all(axis=1)
    if not valid.any():
        return None
    cells, inverse, counts = np.unique(m[valid], axis=0, return_inverse=True, return_counts=True)
    big = np.flatnonzero(counts >= REGIME_MIN_SHARE * n)
    if not 2 <= len(big) <= MAX_REGIMES or counts[big].sum() < REGIME_COVER * n:
        return None
    regime = np.full(n, -1, dtype=np.int64)
    sub = np.full(len(cells), -1, dtype=np.int64)
    sub[big] = np.arange(len(big))
    regime[valid] = sub[np.asarray(inverse).ravel()]
    return {"regime": regime, "shares": [float(c / n) for c in counts[big]]}


def unified_regimes(x: np.ndarray, max_levels: int = 8) -> dict:
    """The unified rule on rows x: tight level columns, kept only when their partition coarsens another level
    column's (consensus: an operating condition moves several columns together), regimes = occupied joint cells.

    Returns {"level_columns", "columns" (kept, empty when the cells are not valid), "dropped", "levels"
    ({column: level count}), "n_regimes", "shares" (descending)}."""
    x = np.asarray(x, dtype=np.float64)
    out = {"level_columns": [], "columns": [], "dropped": [], "levels": {}, "n_regimes": 0, "shares": []}
    if x.ndim != 2 or len(x) < 20:
        return out
    levels = {}
    for j in range(x.shape[1]):
        lab = level_labels(x[:, j], max_levels)
        if lab is not None:
            levels[j] = lab
    kept = [j for j in levels if any(_coarsening(levels[j], levels[k]) >= REGIME_PURITY for k in levels if k != j)]
    out.update(level_columns=sorted(levels), dropped=sorted(set(levels) - set(kept)))
    if not kept:
        return out
    cells = joint_cells([levels[j] for j in kept])
    if cells is None:
        return out
    out.update(columns=sorted(kept), levels={j: int(levels[j].max() + 1) for j in sorted(kept)},
               n_regimes=len(cells["shares"]), shares=sorted(cells["shares"], reverse=True))
    return out


def fit_regime_cells(x: np.ndarray, columns: list[int], seed: int) -> dict:
    """Regime centres from the occupied joint level cells of `columns` (cell means in the regime standardised
    space); falls back to fit_regimes when the columns do not form valid cells on these rows."""
    values = np.asarray(x, dtype=np.float64)[:, columns]
    labels = [level_labels(values[:, i]) for i in range(values.shape[1])]
    cells = None if any(lab is None for lab in labels) else joint_cells(labels)
    if cells is None:
        return fit_regimes(x, columns, seed)
    mean, scale = values.mean(axis=0), _robust_scale(values)
    v = (values - mean) / scale
    centers = np.array([v[cells["regime"] == r].mean(axis=0) for r in range(len(cells["shares"]))])
    order = np.lexsort(centers.T[::-1])
    return {"regime_mean": mean, "regime_scale": scale, "regime_centers": centers[order]}


def add_branch(state: ModelState, spec: BranchSpec, train: Dataset) -> ModelState:
    """Attach a zero-initialised residual branch: output = trunk(x) + gate(x) * g(x).

    g(x) = tanh(u @ W1 + b1) @ W2 + b2 with u = [arcsinh((x - m) / s), derived features,
    arcsinh(x_j / c_j) for the skewed `derived_columns` (c_j = median |x_j|), regime one-hot]; m, s, c,
    derived statistics, regime clusters and novelty statistics come from `train` only. W1 is a small
    random matrix, W2 and b2 are exactly 0, so the output equals the parent's at step 0. The optional
    novelty gate sigmoid(a * (dist(x) - c)) grows with the distance from the old (non-new) training rows.
    """
    if state.extension is not None and state.extension["spec"].get("branch"):
        raise ValueError("state already has a residual branch")
    if type(spec.hidden) is not int or spec.hidden < 1:
        raise ValueError("branch hidden must be a positive integer")
    x = np.asarray(train.x, dtype=np.float64)
    d = len(state.meta["paths"])
    if x.ndim != 2 or x.shape[1] != d or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("invalid training matrix for branch statistics")
    derived = list(spec.derived)
    for name in derived:
        if name not in forward.DERIVED:
            raise ValueError(f"unknown derived feature {name!r}; supported: {forward.DERIVED}")
    if len(set(derived)) != len(derived):
        raise ValueError("duplicate derived features")
    columns = list(spec.regime_columns or [])
    if any(type(c) is not int and not isinstance(c, np.integer) for c in columns) or len(set(columns)) != len(columns) \
            or any(not 0 <= int(c) < d for c in columns):
        raise ValueError("regime_columns must be distinct feature indices")
    columns = [int(c) for c in columns]
    skewed = list(spec.derived_columns or [])
    if any(type(c) is not int and not isinstance(c, np.integer) for c in skewed) or len(set(skewed)) != len(skewed)             or any(not 0 <= int(c) < d for c in skewed):
        raise ValueError("derived_columns must be distinct feature indices")
    skewed = [int(c) for c in skewed]
    result = clone_state(state)
    ext = result.extension if result.extension is not None else _empty_extension(result.meta)
    fixed = ext["fixed"]
    fixed["branch_mean"], fixed["branch_scale"] = x.mean(axis=0), _robust_scale(x)
    for name in derived:
        raw = forward.derived_raw(name, x, fixed["branch_mean"], fixed["branch_scale"])
        fixed[f"branch_derived_{name}_mean"], fixed[f"branch_derived_{name}_scale"] = raw.mean(axis=0), _robust_scale(raw)
    if skewed:
        fixed["branch_columns_c"] = _median_magnitude(x[:, skewed])
    n_regimes = 0
    if columns:
        fit = fit_regime_cells if getattr(spec, "regime_cells", False) else fit_regimes
        fixed.update(fit(x, columns, spec.seed))
        n_regimes = len(fixed["regime_centers"])
    ext["spec"]["branch"] = {"hidden": spec.hidden, "weight_decay": float(spec.weight_decay),
                             "novelty_gate": bool(spec.novelty_gate), "derived": derived,
                             "regime_columns": columns or None, "n_regimes": n_regimes, "seed": int(spec.seed),
                             "derived_columns": skewed or None,
                             "inputs": d * (1 + len(derived)) + len(skewed) + n_regimes}
    width = ext["spec"]["branch"]["inputs"]
    rng = np.random.default_rng(np.random.SeedSequence([int(spec.seed), width, spec.hidden]))
    out = _output_size(result.meta)
    _add_param(ext, "branch_w1", rng.normal(0, 0.5 / math.sqrt(width), (width, spec.hidden)))
    _add_param(ext, "branch_b1", np.zeros(spec.hidden))
    _add_param(ext, "branch_w2", np.zeros((spec.hidden, out)))
    _add_param(ext, "branch_b2", np.zeros(out))
    if spec.novelty_gate:
        old = ~np.asarray(train.new, dtype=bool)
        reference = x[old] if old.any() else x
        fixed["branch_old_mean"], fixed["branch_old_scale"] = reference.mean(axis=0), _robust_scale(reference)
        result.extension = ext
        distance = forward.novelty_distance(ext, reference)
        median, upper = np.quantile(distance, [0.5, 0.9])
        _add_param(ext, "branch_gate_loga", [math.log(4.0 / max(float(upper - median), 1e-3))])
        _add_param(ext, "branch_gate_c", [float(upper)])
    finalize_extension_spec(ext)
    result.extension = ext
    _check_total(result)
    validate_state(result)
    return result


# ---------------------------------------------------------------- calibration

def add_calibration(state: ModelState, train: Dataset, segments: int = CALIBRATION_SEGMENTS) -> ModelState:
    """Attach an identity-initialised monotone piecewise-linear output map (regression only).

    Knots are quantiles of the current normalized output on the training rows; parameters are an offset
    and per-segment log-slopes, both 0 at start, so the output is unchanged.
    """
    if state.meta["task"] != "regression":
        raise ValueError("monotone calibration is only defined for regression")
    if state.extension is not None and state.extension["spec"].get("calibration"):
        raise ValueError("state already has a calibration")
    _, out = forward.raw_output(state, np.asarray(train.x, dtype=np.float64))
    knots = np.unique(np.quantile(out[:, 0], np.linspace(0, 1, segments + 1)))
    if len(knots) < 2:
        knots = np.array([knots[0] - 1.0, knots[0] + 1.0])
    result = clone_state(state)
    ext = result.extension if result.extension is not None else _empty_extension(result.meta)
    ext["fixed"]["calib_knots"] = knots.astype(np.float64)
    _add_param(ext, "calib_offset", np.zeros(1))
    _add_param(ext, "calib_logslope", np.zeros(len(knots) - 1))
    ext["spec"]["calibration"] = {"kind": "monotone", "segments": len(knots) - 1}
    finalize_extension_spec(ext)
    result.extension = ext
    _check_total(result)
    validate_state(result)
    return result


# ---------------------------------------------------------------- interpolation and averaging

def _check_compatible(states: list[ModelState]) -> None:
    first = states[0]
    for other in states[1:]:
        if other.meta["paths"] != first.meta["paths"] or other.meta["classes"] != first.meta["classes"] \
                or other.meta["task"] != first.meta["task"]:
            raise ValueError("states describe different tasks")
        for name in PARAMETERS:
            if other.trunk[name].shape != first.trunk[name].shape:
                raise ValueError("trunk shapes differ")
        if not (np.array_equal(other.mean, first.mean) and np.array_equal(other.scale, first.scale)):
            raise ValueError("trunk normalization differs")
        if (first.extension is None) != (other.extension is None):
            raise ValueError("extension presence differs")
        if first.extension is not None:
            a, b = first.extension, other.extension
            # widen records and per-group Adam step counters may differ between compatible states
            spec_a = {k: v for k, v in a["spec"].items() if k not in ("widen", "adam_steps")}
            spec_b = {k: v for k, v in b["spec"].items() if k not in ("widen", "adam_steps")}
            if spec_a != spec_b or set(a["fixed"]) != set(b["fixed"]) or set(a["params"]) != set(b["params"]):
                raise ValueError("extension structures differ")
            if any(not np.array_equal(a["fixed"][k], b["fixed"][k]) for k in a["fixed"]):
                raise ValueError("extension fixed statistics differ")


def _combine(states: list[ModelState], coefficients: list[float], meta_from: ModelState) -> ModelState:
    result = clone_state(meta_from)

    def mix(get):
        return sum(c * get(s) for c, s in zip(coefficients, states))

    for name in PARAMETERS:
        result.trunk[name] = mix(lambda s: s.trunk[name])
        result.adam_first[name] = mix(lambda s: s.adam_first[name])
        result.adam_second[name] = np.maximum(mix(lambda s: s.adam_second[name]), 0.0)
    if result.extension is not None:
        for name in result.extension["params"]:
            result.extension["params"][name] = mix(lambda s: s.extension["params"][name])
            result.extension["adam_first"][name] = mix(lambda s: s.extension["adam_first"][name])
            result.extension["adam_second"][name] = np.maximum(mix(lambda s: s.extension["adam_second"][name]), 0.0)
    validate_state(result)
    return result


def interpolate(a: ModelState, b: ModelState, alpha: float) -> ModelState:
    """Return (1 - alpha) * a + alpha * b for weights, Adam moments and extension parameters.

    Both states must share structure and fixed statistics. alpha == 0 returns a copy of `a`; otherwise the
    metadata (steps, epochs, ...) is taken from `b`, the later state.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    _check_compatible([a, b])
    if alpha == 0.0:
        return clone_state(a)
    return _combine([a, b], [1.0 - alpha, alpha], b)


def average(states: list[ModelState]) -> ModelState:
    """Uniform average of compatible states; metadata from the state with the most steps."""
    if not states:
        raise ValueError("average needs at least one state")
    _check_compatible(states)
    latest = max(states, key=lambda s: (s.meta["steps"], s.meta["epochs"]))
    return _combine(states, [1.0 / len(states)] * len(states), latest)


# ---------------------------------------------------------------- output-layer solve

def solve_output(state: ModelState, train: Dataset, ridge: float, sample_weight: np.ndarray | None = None) -> ModelState:
    """Re-solve the trunk output layer (w2, b2) on training-row hidden activations.

    The objective is the weighted mean training loss plus ridge * ||theta - theta_current||^2, with the
    rest of the network (hidden layer, branch contribution) held fixed:
    - regression: weighted least squares in normalized target units, closed form (normal equations);
    - classification: multinomial logistic regression, a smooth convex problem solved with SciPy L-BFGS
      starting from the current weights.
    Pulling toward the current weights (instead of zero) keeps the solution near the trained model.
    Not defined together with monotone calibration. Adam state, steps and epochs are left unchanged.
    """
    if ridge < 0 or not math.isfinite(ridge):
        raise ValueError("ridge must be a finite nonnegative number")
    if state.extension is not None and state.extension["spec"].get("calibration"):
        raise ValueError("solve_output is not defined together with monotone calibration")
    x = np.asarray(train.x, dtype=np.float64)
    n = len(x)
    weight = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weight.shape != (n,) or np.any(weight < 0) or not np.all(np.isfinite(weight)) or weight.sum() <= 0:
        raise ValueError("invalid sample weights")
    weight = weight / weight.mean()
    hidden, out = forward.raw_output(state, x)
    offset = out - (hidden @ state.trunk["w2"] + state.trunk["b2"])  # branch contribution
    design = np.concatenate([hidden, np.ones((n, 1))], axis=1)
    theta0 = np.concatenate([state.trunk["w2"], state.trunk["b2"][None, :]], axis=0)
    p, k = theta0.shape
    result = clone_state(state)
    if state.meta["task"] == "regression":
        target = (train.y - state.meta["target_mean"]) / state.meta["target_scale"] - offset[:, 0]
        gram = (design * weight[:, None]).T @ design / n + ridge * np.eye(p)
        rhs = (design * weight[:, None]).T @ target / n + ridge * theta0[:, 0]
        theta = np.linalg.solve(gram, rhs)[:, None]
    else:
        from scipy.optimize import minimize

        y = np.asarray(train.y, dtype=np.int64)
        onehot = np.eye(k)[y]

        def objective(flat):
            t = flat.reshape(p, k)
            logits = design @ t + offset
            logits -= logits.max(axis=1, keepdims=True)
            log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            prob = np.exp(log_prob)
            value = -np.sum(weight * log_prob[np.arange(n), y]) / n + ridge * np.sum((t - theta0) ** 2)
            grad = design.T @ ((prob - onehot) * weight[:, None]) / n + 2 * ridge * (t - theta0)
            return value, grad.ravel()

        solved = minimize(objective, theta0.ravel(), jac=True, method="L-BFGS-B",
                          options={"maxiter": 500, "gtol": 1e-10, "ftol": 1e-14})
        theta = solved.x.reshape(p, k)
    if not np.all(np.isfinite(theta)):
        raise ValueError("output solve produced nonfinite weights")
    result.trunk["w2"], result.trunk["b2"] = np.ascontiguousarray(theta[:-1]), np.ascontiguousarray(theta[-1])
    validate_state(result)
    return result
