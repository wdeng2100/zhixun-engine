"""Pure NumPy data analyzers used by the toolbox.

Everything here is derived from the data itself: no class names, feature
indices, device names, batch sizes or life lengths are hard coded.
All statistics are computed on the rows that are passed in (callers pass
training rows only).
"""
from __future__ import annotations

import numpy as np

CLIP = 10.0


# ---------------------------------------------------------------- forward
def forward_numpy(trunk: dict, mean: np.ndarray, scale: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Official trunk forward: standardize, clip, tanh hidden layer, linear output."""
    z = np.clip((np.asarray(x, dtype=np.float64) - mean) / scale, -CLIP, CLIP)
    h = np.tanh(z @ trunk["w1"] + trunk["b1"])
    return h @ trunk["w2"] + trunk["b2"]


def parent_outputs(state, x: np.ndarray, predict_fn=None) -> np.ndarray:
    """Raw parent outputs on x. predict_fn (if given) wins over the trunk-only forward."""
    if predict_fn is not None:
        return np.asarray(predict_fn(x), dtype=np.float64)
    return forward_numpy(state.trunk, state.mean, state.scale, x)


def parent_predictions(state, x: np.ndarray, kind: str, predict_fn=None) -> np.ndarray:
    out = parent_outputs(state, x, predict_fn)
    if kind == "classification":
        return np.argmax(out, axis=1) if out.ndim == 2 else (out > 0.5).astype(np.int64)
    return out.reshape(len(x), -1)[:, 0]


# ---------------------------------------------------------------- classes
def class_counts(y: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(y).astype(np.int64)
    return np.bincount(y[(y >= 0) & (y < n_classes)], minlength=n_classes).astype(np.float64)


def class_distribution(y: np.ndarray, n_classes: int) -> np.ndarray:
    c = class_counts(y, n_classes)
    return c / max(c.sum(), 1.0)


def class_imbalance_ratio(y: np.ndarray, n_classes: int) -> float:
    """Largest over smallest non-empty class count."""
    c = class_counts(y, n_classes)
    c = c[c > 0]
    return float(c.max() / c.min()) if len(c) else 1.0


def confusion_matrix(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, dtype=np.int64), np.asarray(pred, dtype=np.int64)), 1)
    return cm


def confusable_pairs(cm: np.ndarray, top: int = 3) -> list[dict]:
    """Class pairs ranked by mutual errors cm[i,j] + cm[j,i] (i < j).

    Each item: {"pair": (i, j), "errors": int, "share": errors / all errors}.
    """
    k = cm.shape[0]
    total = float(cm.sum() - np.trace(cm))
    items = []
    for i in range(k):
        for j in range(i + 1, k):
            e = int(cm[i, j] + cm[j, i])
            if e > 0:
                items.append({"pair": (i, j), "errors": e, "share": e / total if total > 0 else 0.0})
    items.sort(key=lambda d: (-d["errors"], d["pair"]))
    return items[:top]


def most_confusable_pair(state, train, task, predict_fn=None, rank: int = 0) -> dict | None:
    """Pair of classes the parent mixes up most on training rows (None if no errors)."""
    if task.kind != "classification" or len(train.y) == 0:
        return None
    k = len(task.classes) if task.classes else int(train.y.max()) + 1
    pred = parent_predictions(state, train.x, "classification", predict_fn)
    cm = confusion_matrix(train.y, pred, k)
    pairs = confusable_pairs(cm, top=max(rank + 1, 1))
    if not pairs:
        return None
    item = dict(pairs[min(rank, len(pairs) - 1)])
    item["confusion"] = cm
    return item


# ---------------------------------------------------------------- features
def _skewness(col: np.ndarray) -> float:
    s = col.std()
    if s <= 0:
        return 0.0
    return float(np.mean(((col - col.mean()) / s) ** 3))


def skewed_features(x: np.ndarray, skew_threshold: float = 2.0, orders_threshold: float = 1.5) -> list[dict]:
    """Columns whose values span orders of magnitude with a heavy one-sided tail.

    A column qualifies when |skewness| >= skew_threshold and
    log10(max|x| / median|x|) >= orders_threshold (medians are floored by a
    small fraction of the column std so that zero-centred columns are not flagged).
    """
    x = np.asarray(x, dtype=np.float64)
    out = []
    if x.ndim != 2 or len(x) < 8:
        return out
    for j in range(x.shape[1]):
        col = x[:, j]
        sd = col.std()
        if sd <= 0 or not np.isfinite(sd):
            continue
        a = np.abs(col)
        orders = float(np.log10((a.max() + 1e-12) / (np.median(a) + 1e-3 * sd)))
        sk = _skewness(col)
        if abs(sk) >= skew_threshold and orders >= orders_threshold:
            out.append({"column": j, "skew": sk, "orders": orders})
    return out


def regime_columns(x: np.ndarray, max_levels: int = 8, min_share: float = 0.02,
                   gap_fraction: float = 0.1, tight: float = 0.3, max_columns: int = 4,
                   rule: str = "legacy") -> list[dict]:
    """Columns that look like binned operating conditions.

    rule "unified" (threshold regime_rule): the shared rule of rsi.core.weights.unified_regimes (tight level
    columns, consensus across columns, regimes = occupied joint cells); returns [{"column", "levels",
    "n_regimes"}] and ignores the legacy parameters below. rule "legacy" (default):

    A column is a regime column when its rows fall into 2..max_levels well
    separated clusters (1-D gaps of at least gap_fraction of the robust range),
    each kept cluster holds at least min_share of the rows, and the pooled
    within-cluster spread is at most `tight` of the total spread.
    Candidates are ranked by tightness; a column whose row partition repeats an
    already accepted column (a sensor that merely follows the regime) is dropped,
    and at most max_columns are returned (in column order).
    Returns [{"column", "levels", "centers", "shares", "tightness"}].
    """
    x = np.asarray(x, dtype=np.float64)
    if rule == "unified":
        from rsi.core.weights import unified_regimes
        found = unified_regimes(x, max_levels)
        return [{"column": int(j), "levels": int(found["levels"][j]), "n_regimes": int(found["n_regimes"])}
                for j in found["columns"]]
    n = len(x)
    out = []
    if x.ndim != 2 or n < 20:
        return out
    for j in range(x.shape[1]):
        col = x[:, j]
        total_sd = col.std()
        if total_sd <= 0 or not np.isfinite(total_sd):
            continue
        order = np.argsort(col)
        s = col[order]
        lo, hi = np.percentile(col, [1, 99])
        rng = hi - lo if hi > lo else s[-1] - s[0]
        if rng <= 0:
            continue
        gaps = np.diff(s)
        cuts = np.where(gaps >= gap_fraction * rng)[0]
        if len(cuts) == 0:
            continue
        bounds = np.concatenate([[0], cuts + 1, [n]])
        segs = [s[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
        kept = [g for g in segs if len(g) >= max(2, int(min_share * n))]
        if len(kept) < 2 or len(kept) > max_levels or len(segs) > 3 * max_levels:
            continue
        kept_n = sum(len(g) for g in kept)
        if kept_n < 0.9 * n:
            continue
        pooled = np.sqrt(sum(((g - g.mean()) ** 2).sum() for g in kept) / kept_n)
        if pooled > tight * total_sd:
            continue
        labels = np.full(n, -1, dtype=np.int64)
        segid = np.zeros(n, dtype=np.int64)
        for si in range(len(bounds) - 1):
            segid[order[bounds[si]:bounds[si + 1]]] = si
        kept_ids = [si for si in range(len(segs)) if len(segs[si]) >= max(2, int(min_share * n))]
        for lab, si in enumerate(kept_ids):
            labels[segid == si] = lab
        out.append({"column": j, "levels": len(kept),
                    "centers": [float(g.mean()) for g in kept],
                    "shares": [len(g) / n for g in kept],
                    "tightness": float(pooled / total_sd), "_labels": labels})
    out.sort(key=lambda d: (d["tightness"], d["column"]))
    accepted: list[dict] = []
    for cand in out:
        if any(_same_partition(cand["_labels"], a["_labels"]) for a in accepted):
            continue
        accepted.append(cand)
        if len(accepted) >= max_columns:
            break
    accepted.sort(key=lambda d: d["column"])
    for a in accepted:
        a.pop("_labels")
    return accepted


def _same_partition(a: np.ndarray, b: np.ndarray, purity: float = 0.95) -> bool:
    """True when every cluster of a maps (>= purity) into one cluster of b and vice versa."""
    ok = (a >= 0) & (b >= 0)
    if ok.sum() == 0:
        return False
    a, b = a[ok], b[ok]
    for u, v in ((a, b), (b, a)):
        tab = {}
        for i, j in zip(u, v):
            tab.setdefault(i, {}).setdefault(j, 0)
            tab[i][j] += 1
        agree = sum(max(d.values()) for d in tab.values())
        if agree < purity * len(u):
            return False
    return True


# ---------------------------------------------------------------- new rows
def new_row_summary(ds) -> dict:
    new = np.asarray(ds.new, dtype=bool)
    n = len(new)
    return {"n_new": int(new.sum()), "n_old": int(n - new.sum()),
            "share": float(new.sum() / n) if n else 0.0}


def novelty_scores(x: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Per-row robust z-distance to the old rows (median/MAD), averaged over columns, clipped."""
    x = np.asarray(x, dtype=np.float64)
    old = x[~np.asarray(new, dtype=bool)]
    if len(old) == 0:
        return np.zeros(len(x))
    med = np.median(old, axis=0)
    mad = np.median(np.abs(old - med), axis=0)
    sd = old.std(axis=0)
    sc = np.where(mad > 0, 1.4826 * mad, np.where(sd > 0, sd, 1.0))
    z = np.clip(np.abs((x - med) / sc), 0, 50.0)
    return z.mean(axis=1)


def has_new_device(train, ratio: float = 2.0) -> bool:
    """New rows sit clearly farther from the old rows than old rows sit from each other."""
    new = np.asarray(train.new, dtype=bool)
    if new.sum() == 0 or (~new).sum() == 0:
        return False
    sc = novelty_scores(train.x, new)
    return bool(np.median(sc[new]) >= ratio * max(np.median(sc[~new]), 1e-9))


# ---------------------------------------------------------------- weights
def normalize_weights(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    m = w.mean() if len(w) else 1.0
    return w / m if m > 0 else np.ones_like(w)


def recency_weights(group: np.ndarray, decay: float) -> np.ndarray:
    """decay ** (latest_group - group), mean normalised to 1."""
    g = np.asarray(group, dtype=np.int64)
    if len(g) == 0:
        return np.ones(0)
    return normalize_weights(decay ** (g.max() - g).astype(np.float64))


def has_addon(parent, kind: str) -> bool:
    """True when the parent's extension carries the named add-on ("tree", "view")."""
    ext = getattr(parent, "extension", None)
    return bool(ext is not None and ext["spec"].get(kind))


def object_weights(ids, power: float = 1.0, group=None, min_rows: int = 5) -> tuple[np.ndarray, dict]:
    """Row weights (1 / rows of the row's object) ** power, mean 1: with power 1 every object (device, engine,
    batch; read from the row id by dropping its trailing counter) carries the same total weight.

    Rows whose id names an object of fewer than ``min_rows`` rows (for example ids without a counter) are pooled
    by their arrival stage (``group``), so a handful of such rows never counts as many objects.
    Returns (weights, info); the weights are all 1 when the ids carry no object structure."""
    from rsi.strategy.objects import object_keys
    keys = object_keys(ids).astype(str)
    names, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    small = counts[inverse] < int(min_rows)
    if small.any() and not small.all():
        stage = np.zeros(len(keys), dtype=np.int64) if group is None else np.asarray(group, dtype=np.int64)
        keys = np.where(small, np.char.add("<loose rows of stage> ", stage.astype(str)), keys)
    names, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    info = {"objects": int(len(names)), "largest": int(counts.max()) if len(counts) else 0,
            "median": float(np.median(counts)) if len(counts) else 0.0}
    if len(names) < 2 or len(names) >= max(2, int(0.5 * len(keys))):
        return np.ones(len(keys)), dict(info, structure=False)
    return normalize_weights((1.0 / counts[inverse]) ** float(power)), dict(info, structure=True)


def new_weights(new: np.ndarray, weight: float) -> np.ndarray:
    new = np.asarray(new, dtype=bool)
    return normalize_weights(np.where(new, float(weight), 1.0))


def replay_mix_weights(new: np.ndarray, new_fraction: float) -> np.ndarray:
    """Weights so that new rows hold `new_fraction` of the total weight mass."""
    new = np.asarray(new, dtype=bool)
    n_new, n_old = int(new.sum()), int((~new).sum())
    if n_new == 0 or n_old == 0:
        return np.ones(len(new))
    w = np.where(new, new_fraction / n_new, (1.0 - new_fraction) / n_old)
    return normalize_weights(w)


def balanced_class_weights(y: np.ndarray, n_classes: int, power: float) -> np.ndarray:
    """(n / (k * count_c)) ** power per class, empty classes get 1, mean over rows is 1."""
    c = class_counts(y, n_classes)
    n = c.sum()
    k = max(int((c > 0).sum()), 1)
    w = np.ones(n_classes)
    nz = c > 0
    w[nz] = (n / (k * c[nz])) ** power
    mean_w = float((w * c).sum() / n) if n > 0 else 1.0
    return w / mean_w if mean_w > 0 else w


# ---------------------------------------------------------------- sizes
def trunk_param_count(trunk: dict) -> int:
    return int(sum(np.asarray(trunk[k]).size for k in ("w1", "b1", "w2", "b2")))


def extension_param_count(ext: dict | None) -> int:
    """Trainable plus fixed extension parameters (the core count: ext["params"] and ext["fixed"] groups)."""
    from rsi.core.checkpoint import extension_parameter_count
    return extension_parameter_count(ext)


def max_branch_hidden(state, d_in: int, d_out: int, limit: int = 100_000, cap: int = 64) -> int:
    """Largest branch hidden width that keeps trunk + extension + new branch below `limit`."""
    used = trunk_param_count(state.trunk) + extension_param_count(state.extension)
    per_unit = d_in + 1 + d_out
    # branch own standardization (mean, scale) costs 2 * d_in
    room = (limit - 1 - used - d_out - 2 * d_in) // per_unit
    return int(max(0, min(cap, room)))


def max_widen(state, limit: int = 100_000, hidden_cap: int = 128) -> int:
    """Largest number of extra trunk hidden units (hidden <= 128, parameters < limit)."""
    w1, w2 = state.trunk["w1"], state.trunk["w2"]
    d_in, h, d_out = w1.shape[0], w1.shape[1], w2.shape[1]
    used = trunk_param_count(state.trunk) + extension_param_count(state.extension)
    per_unit = d_in + 1 + d_out
    room = (limit - 1 - used) // per_unit
    return int(max(0, min(hidden_cap - h, room)))


# ---------------------------------------------------------------- lineage parts
def has_branch(state) -> bool:
    ext = state.extension
    return bool(ext and ext.get("spec", {}).get("branch"))


def has_calibration(state) -> bool:
    ext = state.extension
    return bool(ext and ext.get("spec", {}).get("calibration"))
