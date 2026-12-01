"""Additive residual-tree extension for regression (zero at start). NumPy only at prediction time.

The official network keeps training as usual; a boosted tree ensemble adds a correction to its output:

    raw output = network(x) [+ branch(x)] + output(ext, x)          (normalized network units)

`output` is exactly 0 when the ensemble has no trees, so attaching an empty extension leaves every prediction
unchanged bit for bit. Trees read only x: the rows are assigned to operating regimes (found in the training data
with the unified regime rule of rsi.core.weights, no column names), every column is standardized within its
regime, and the tree features are [regime-standardized x, raw x].

Arrays (all float64, ``ext["fixed"]``, compact complete binary trees of depth d, heap order, root 0, children
2i+1 / 2i+2): ``tree_feature`` (T, 2^d - 1) split column, ``tree_threshold`` (T, 2^d - 1) (go right when the
feature value >= threshold), ``tree_leaf`` (T, 2^d) leaf values already in network units and multiplied by the
learning rate and the blend; ``tree_regime_mean``, ``tree_regime_scale``, ``tree_regime_centers`` (assignment on
the regime columns), ``tree_zmean``, ``tree_zscale`` (per regime, every column). Settings: ``ext["spec"]["tree"]``.

Training is the post operation ``tree_residual`` (TrainPlan.post): fn(state, fit, weight, val, op, context).
"""
from __future__ import annotations

import copy
import hashlib
import threading
import time

import numpy as np

TREE_FORMAT = "rsi-tree-residual-2"
PASS = 1e300          # threshold of a node that does not split: every row goes left (finite, as validation requires)
DEFAULTS = {
    "mode": "refit",          # "refit": drop old trees, fit the current network's residual; "extend": add trees
    "rounds": 200,            # trees to add (cut to fit the parameter limit and `budget_s`)
    "depth": 5,
    "learning_rate": 0.15,
    "max_bin": 64,
    "subsample": 0.5,         # rows per tree
    "colsample": 0.5,         # columns per tree (histograms are built for these columns only)
    "min_child_weight": 30.0, # weighted rows per child
    "reg_lambda": 12.0,
    "blend": 0.75,            # share of the fitted trees in the prediction
    "loss": "squared",        # "squared" | "nasa" (exp(e/10)-1 over, exp(-e/13)-1 under, divided by temperature)
    "temperature": 1.0,
    "clip": None,             # bound on the tree correction in target units, e.g. 40 -> [-40, 40]
    "up": 10.0,               # total prediction <= anchor model + up (target units); anchor = model first attached to
    "down": None,             # total prediction >= anchor model - down (target units)
    "cap_q": 0.95,            # total prediction <= this quantile of the training labels of the row's regime
    "blend_grid": None,       # e.g. [0.5, 0.75, 1.0]: pick the blend on validation RMSE (selection only)
    "seed": 481,
    "budget_s": None,         # CPU seconds for the tree fit; stops adding trees beyond it
    "support_guard": False,   # back off towards the anchor trunk beyond the training sensor range
}
_KEYS = set(DEFAULTS) | {"op"}


# ------------------------------------------------------------------------------------------ prediction

def _regime(fixed: dict, spec: dict, x: np.ndarray) -> np.ndarray:
    columns = spec.get("regime_columns") or []
    if not columns:
        return np.zeros(len(x), dtype=np.int64)
    v = (x[:, columns] - fixed["tree_regime_mean"]) / fixed["tree_regime_scale"]
    d = ((v[:, None, :] - fixed["tree_regime_centers"][None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def features(ext: dict, x: np.ndarray) -> np.ndarray:
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    x = np.asarray(x, dtype=np.float64)
    k = _regime(fixed, spec, x)
    z = np.clip((x - fixed["tree_zmean"][k]) / fixed["tree_zscale"][k], -12.0, 12.0)
    return np.concatenate((z, x), axis=1)


def _sum_trees(feat: np.ndarray, thr: np.ndarray, leaf: np.ndarray, f: np.ndarray, depth: int) -> np.ndarray:
    """Sum over trees for every row of feature matrix f.

    Nodes are addressed by one global index (tree * inner + node), so a level costs three flat gathers per block of
    rows; blocks are small enough to stay in the cache. Same leaves, same order of the sum as a per-tree walk."""
    if len(leaf) == 0:
        return np.zeros(len(f))
    trees, inner, width = leaf.shape[0], 2 ** depth - 1, f.shape[1]
    fi = np.ascontiguousarray(feat.astype(np.int64).ravel())
    th = np.ascontiguousarray(thr.ravel())
    lf = np.ascontiguousarray(leaf.ravel())
    base = np.arange(trees, dtype=np.int64) * inner
    step = 1 - base                                              # g' = 2 g + step + right, g = base + node
    leaf_off = np.arange(trees, dtype=np.int64) * leaf.shape[1] - inner - base
    f = np.ascontiguousarray(f, dtype=np.float64)
    block = 128
    row_full = (np.arange(block, dtype=np.int64) * width)[:, None]
    start_nodes = np.broadcast_to(base, (block, trees))
    out = np.empty(len(f))
    for start in range(0, len(f), block):
        part = f[start:start + block]
        flat = part.ravel()
        g = start_nodes[:len(part)].copy()
        for _ in range(depth):
            right = flat.take(fi.take(g) + row_full[:len(part)]) >= th.take(g)
            g += g
            g += step
            g += right
        out[start:start + block] = lf.take(g + leaf_off).sum(axis=1)
    return out


def bounded(spec: dict) -> bool:
    return any(spec.get(key) is not None for key in ("up_units", "down_units", "cap", "support_limit"))


def anchor_output(fixed: dict, x: np.ndarray) -> np.ndarray:
    """Network output (network units) of the model the extension was first attached to (tree_anchor_*)."""
    z = np.clip((x - fixed["tree_anchor_mean"]) / fixed["tree_anchor_scale"], -10, 10)
    return np.tanh(z @ fixed["tree_anchor_w1"] + fixed["tree_anchor_b1"]) @ fixed["tree_anchor_w2"] + fixed["tree_anchor_b2"]


def output(ext: dict, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Additive contribution (n, 1) to the regression output in network units; exactly 0 without trees.

    With bounds in the spec (up_units / down_units: limits around the anchor model's output; cap: per-regime
    upper limit) the contribution also moves the total `out + contribution` inside them, so `out` (the output
    without the trees, shape (n, 1)) must be given."""
    x = np.asarray(x, dtype=np.float64)
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    if len(fixed["tree_leaf"]) == 0:
        result = np.zeros((len(x), 1))
    elif len(x) == 1:
        result = _output_one(ext, x, out)
    else:
        result = _output_batch(ext, x, out)
    shift = spec.get("shift_units")
    if shift:
        # Output shift of the post operation output_shift, added after the bounds so they move with it.
        result = result + float(shift)
    by_regime = fixed.get("tree_shift_by_regime")
    if by_regime is not None:
        # Per-regime output shift (output_shift with by="regime"), taken at the row's regime, after the bounds.
        result = result + by_regime[_regime(fixed, spec, x)][:, None]
    return _finite_exit(result, out)


def _finite_exit(result: np.ndarray, out) -> np.ndarray:
    """Rows whose contribution (or total with `out`) is not finite fall back to the network output: their
    contribution becomes 0, and the regression prediction clips the network output at 0 as usual. Finite results
    are returned as they are, bit for bit."""
    bad = ~np.isfinite(result[:, 0])
    if out is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            bad |= ~np.isfinite(np.asarray(out, dtype=np.float64)[:, 0] + result[:, 0])
    if not bad.any():
        return result
    fixed_result = np.array(result, dtype=np.float64, copy=True)
    fixed_result[bad, 0] = 0.0
    return fixed_result


def _output_batch(ext: dict, x: np.ndarray, out) -> np.ndarray:
    """Batch path of output() (also the reference of the single-row path)."""
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    if len(fixed["tree_leaf"]) == 0:
        return np.zeros((len(x), 1))
    total = _batch_total(ext, x)
    clip = spec.get("clip_units")
    if clip is not None:
        total = np.clip(total, -clip, clip)
    if not bounded(spec):
        return np.array(total, dtype=np.float64)[:, None]
    if out is None:
        raise ValueError("this tree extension bounds the total output: call addon_tree.output(ext, x, out)")
    base = np.asarray(out, dtype=np.float64)[:, 0]
    full = base + total
    support = spec.get("support_limit") is not None
    if support or spec.get("up_units") is not None or spec.get("down_units") is not None:
        anchor = np.maximum(anchor_output(fixed, x)[:, 0], spec["zero_units"])   # the anchor's prediction, clipped at 0
        if spec.get("up_units") is not None:
            full = np.minimum(full, anchor + spec["up_units"])
        if spec.get("down_units") is not None:
            full = np.maximum(full, anchor - spec["down_units"])
    if support or spec.get("cap") is not None:
        regime = _regime(fixed, spec, x)
        if spec.get("cap") is not None:
            full = np.minimum(full, fixed["tree_cap"][regime])
        if support:
            from .tree_support import guarded
            full = guarded(fixed, spec, x, regime, full, anchor)
    return (full - base)[:, None]


_TOTALS: dict = {}          # (ensemble key, rows key) -> tree sums; a handful of large batches per training round
_TOTALS_LOCK = threading.Lock()
TOTALS_MIN_ROWS = 1024
TOTALS_KEEP = 6


def _array_key(array: np.ndarray) -> tuple:
    """Hash logical C-order contents so views, copies and in-place changes are handled consistently."""
    contiguous = np.ascontiguousarray(array)
    return contiguous.shape, contiguous.dtype.str, hashlib.sha256(contiguous).digest()


def _batch_total(ext: dict, x: np.ndarray) -> np.ndarray:
    """Tree sums of a batch (before clip and bounds). They depend on the ensemble and the rows only, so the large
    batches of a training round (the training rows, the validation rows) are summed once and reused by the check-up,
    the training target and every candidate's measurement. The rows key is sensitive to the order of the rows."""
    fixed, spec = ext["fixed"], ext["spec"]["tree"]

    def compute():
        return _sum_trees(fixed["tree_feature"], fixed["tree_threshold"], fixed["tree_leaf"], features(ext, x),
                          int(spec["depth"]))
    n = len(x)
    if n < TOTALS_MIN_ROWS:
        return compute()
    columns = tuple(spec.get("regime_columns") or ())
    arrays = ("tree_feature", "tree_threshold", "tree_leaf", "tree_zmean", "tree_zscale")
    if columns:
        arrays += ("tree_regime_mean", "tree_regime_scale", "tree_regime_centers")
    key = (int(spec["depth"]), columns, tuple(_array_key(fixed[name]) for name in arrays), _array_key(x))
    with _TOTALS_LOCK:
        hit = _TOTALS.get(key)
    if hit is not None:
        return hit
    total = compute()
    total.setflags(write=False)
    with _TOTALS_LOCK:
        # Concurrent misses can finish in either order. Keep one result and enforce the entry limit.
        if key in _TOTALS:
            return _TOTALS[key]
        if len(_TOTALS) >= TOTALS_KEEP:
            _TOTALS.pop(next(iter(_TOTALS)))
        _TOTALS[key] = total
    return total


_PREPARED: dict = {}


def _prepared(ext: dict) -> dict:
    """Per-ensemble constants for the single-row path (cached; the leaf array identity is the key)."""
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    key = id(fixed["tree_leaf"])
    hit = _PREPARED.get(key)
    if hit is not None and hit["leaf_ref"] is fixed["tree_leaf"] and hit["spec_ref"] is spec:
        return hit
    depth = int(spec["depth"])
    trees, inner = fixed["tree_leaf"].shape[0], 2 ** depth - 1
    columns = list(spec.get("regime_columns") or [])
    prep = {"leaf_ref": fixed["tree_leaf"], "spec_ref": spec, "depth": depth, "inner": inner,
            "feature": np.ascontiguousarray(fixed["tree_feature"].astype(np.int64).ravel()),
            "threshold": np.ascontiguousarray(fixed["tree_threshold"].ravel()),
            "leaf": np.ascontiguousarray(fixed["tree_leaf"].ravel()),
            "tree_base": np.arange(trees, dtype=np.int64) * inner,
            "step": 1 - np.arange(trees, dtype=np.int64) * inner,          # g' = 2 g + step + right[g], g = base + node
            "leaf_off": np.arange(trees, dtype=np.int64) - inner,          # leaf index = g + leaf_off
            "zeros": np.zeros(trees, dtype=np.int64), "columns": np.asarray(columns, dtype=np.int64),
            "clip": spec.get("clip_units"), "up": spec.get("up_units"), "down": spec.get("down_units"),
            "cap": fixed.get("tree_cap") if spec.get("cap") is not None else None}
    if len(_PREPARED) > 16:
        _PREPARED.clear()
    _PREPARED[key] = prep
    return prep


def _output_one(ext: dict, x: np.ndarray, out) -> np.ndarray:
    """output() for a single row: the same arithmetic as the batch path, without per-call array preparation."""
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    p = _prepared(ext)
    row = x[0]
    if len(p["columns"]):
        v = (row[p["columns"]] - fixed["tree_regime_mean"]) / fixed["tree_regime_scale"]
        k = int(((v - fixed["tree_regime_centers"]) ** 2).sum(axis=1).argmin())
    else:
        k = 0
    z = np.minimum(np.maximum((row - fixed["tree_zmean"][k]) / fixed["tree_zscale"][k], -12.0), 12.0)
    f = np.concatenate((z, row))
    right = (f[p["feature"]] >= p["threshold"]).view(np.int8)   # every node's comparison at once
    g = p["tree_base"].copy()                                     # global node index per tree
    step = p["step"]
    for _ in range(p["depth"]):
        r = right[g]
        g += g
        g += step
        g += r
    total = p["leaf"][g + p["leaf_off"]][None, :].sum(axis=1)
    if p["clip"] is not None:
        total = np.minimum(np.maximum(total, -p["clip"]), p["clip"])
    support = spec.get("support_limit") is not None
    if p["up"] is None and p["down"] is None and p["cap"] is None and not support:
        return total[:, None]
    if out is None:
        raise ValueError("this tree extension bounds the total output: call addon_tree.output(ext, x, out)")
    base = float(out[0, 0])
    full = base + float(total[0])
    if support or p["up"] is not None or p["down"] is not None:
        za = (x - fixed["tree_anchor_mean"]) / fixed["tree_anchor_scale"]
        za = np.minimum(np.maximum(za, -10), 10)
        a = np.tanh(za @ fixed["tree_anchor_w1"] + fixed["tree_anchor_b1"]) @ fixed["tree_anchor_w2"] + fixed["tree_anchor_b2"]
        anchor = max(float(a[0, 0]), spec["zero_units"])
        if p["up"] is not None:
            full = min(full, anchor + p["up"])
        if p["down"] is not None:
            full = max(full, anchor - p["down"])
    if p["cap"] is not None:
        full = min(full, float(p["cap"][k]))
    if support:
        from .tree_support import guarded
        full = guarded(fixed, spec, row, k, full, anchor)
    return np.array([[full - base]])


def element_count(rounds: int, depth: int) -> int:
    return rounds * (2 * (2 ** depth - 1) + 2 ** depth)


# ------------------------------------------------------------------------------------------ boosting (NumPy)

def _cuts(f: np.ndarray, max_bin: int) -> list:
    qs = np.linspace(0, 1, max_bin + 1)[1:-1]
    cuts = []
    for j in range(f.shape[1]):
        col = f[:, j]
        values = np.unique(col)
        c = (values[1:] + values[:-1]) / 2 if len(values) <= max_bin else np.unique(np.quantile(col, qs))
        cuts.append(np.asarray(c, dtype=np.float64))
    return cuts


def _grad(loss: str, e: np.ndarray, temperature: float):
    """Gradient and Hessian of the per-row loss at prediction error e = prediction - target."""
    if loss == "squared":
        return e, np.ones_like(e)
    over, under = 10.0 * temperature, 13.0 * temperature
    a = np.exp(np.minimum(np.where(e > 0, e / over, -e / under), 60.0))
    g = np.where(e > 0, a / over, -a / under)
    h = np.where(e > 0, a / over ** 2, a / under ** 2)
    return g, h


def _hist(idx: np.ndarray, values: np.ndarray, m: int, k: int, nb: int) -> np.ndarray:
    """Histogram (k nodes, m columns, nb bins) from flat indices ordered column-major over rows."""
    out = np.bincount(idx, weights=np.tile(values, m), minlength=m * k * nb)
    return out.reshape(m, k, nb).transpose(1, 0, 2)


def fit_trees(f: np.ndarray, target: np.ndarray, weight: np.ndarray, conf: dict, *, start: np.ndarray | None = None,
              max_rounds: int | None = None) -> dict:
    """Depth-wise histogram boosting of `target` (target units) on features f; returns compact arrays.

    `start` is the current additive prediction of earlier trees (extend mode). Leaf values here are in target units
    times the learning rate; the caller scales them to network units and applies the blend."""
    t0 = time.process_time()
    n, m = f.shape
    depth, lam, mcw = int(conf["depth"]), float(conf["reg_lambda"]), float(conf["min_child_weight"])
    lr, loss, temp = float(conf["learning_rate"]), conf["loss"], float(conf["temperature"])
    rounds = int(conf["rounds"] if max_rounds is None else min(conf["rounds"], max_rounds))
    budget = conf.get("budget_s")
    w = np.asarray(weight, dtype=np.float64)
    cuts = _cuts(f, int(conf["max_bin"]))
    nb = max(len(c) for c in cuts) + 1
    n_cuts = np.array([len(c) for c in cuts])
    dtype = np.uint8 if nb <= 256 else np.int32
    bins_t = np.empty((m, n), dtype=dtype)
    for j, c in enumerate(cuts):
        bins_t[j] = np.searchsorted(c, f[:, j], side="right")
    inner, leaves = 2 ** depth - 1, 2 ** depth
    feat_out = np.zeros((rounds, inner))
    thr_out = np.full((rounds, inner), PASS)
    leaf_out = np.zeros((rounds, leaves))
    rng = np.random.default_rng(int(conf["seed"]))
    pred = np.zeros(n) if start is None else np.asarray(start, dtype=np.float64).copy()
    valid_bin = np.arange(nb)[None, None, :] < n_cuts[None, :, None]
    col_off = np.arange(m, dtype=np.int64) * nb
    all_rows = np.arange(n)
    done = 0
    for t in range(rounds):
        if budget is not None and time.process_time() - t0 > float(budget):
            break
        if conf["subsample"] < 1:
            rows = np.flatnonzero(rng.random(n) < conf["subsample"])
        else:
            rows = np.arange(n)
        cols = np.sort(rng.choice(m, size=max(1, int(round(conf["colsample"] * m))), replace=False))
        ma = len(cols)
        vbin = valid_bin[:, cols]
        g, h = _grad(loss, pred[rows] - target[rows], temp)
        wr = w[rows]
        g, h = g * wr, h * wr
        bt = bins_t[cols][:, rows]
        ns = len(rows)
        # root histogram
        root_idx = (col_off[:ma, None] + bt).ravel()
        G = _hist(root_idx, g, ma, 1, nb)
        H = _hist(root_idx, h, ma, 1, nb)
        C = _hist(root_idx, wr, ma, 1, nb) if loss != "squared" else H
        bin_of = np.full(inner, nb, dtype=np.int64)    # split bin per node (nb: no split), for routing on bins
        pos = np.zeros(ns, dtype=np.int64)            # node index within the current level
        for level in range(depth):
            k = G.shape[0]
            GL, HL, CL = np.cumsum(G, axis=2), np.cumsum(H, axis=2), np.cumsum(C, axis=2)
            Gt, Ht, Ct = GL[:, 0, -1], HL[:, 0, -1], CL[:, 0, -1]
            GR, HR, CR = Gt[:, None, None] - GL, Ht[:, None, None] - HL, Ct[:, None, None] - CL
            gain = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - (Gt ** 2 / (Ht + lam))[:, None, None]
            ok = (CL >= mcw) & (CR >= mcw) & vbin
            gain = np.where(ok, gain, -np.inf).reshape(k, -1)
            best = gain.argmax(axis=1)
            split = np.isfinite(gain[np.arange(k), best]) & (gain[np.arange(k), best] > 1e-12)
            bf, bb = np.divmod(best, nb)
            bb = np.where(split, bb, nb)                 # bin index above every row: nobody goes right
            bf = np.where(split, bf, 0)
            base = 2 ** level - 1
            for i in np.flatnonzero(split):
                feat_out[t, base + i] = cols[bf[i]]
                thr_out[t, base + i] = cuts[cols[bf[i]]][bb[i]]
            bin_of[base:base + k] = bb
            right = bt[bf[pos], np.arange(ns)] > bb[pos]
            child = 2 * pos + right
            if level == depth - 1:
                pos = child
                break
            # child histograms: compute the lighter child, subtract for the heavier one
            left_c = CL[np.arange(k), bf, np.minimum(bb, nb - 1)]
            left_c = np.where(split, left_c, Ct)
            small_right = (Ct - left_c) <= left_c          # per parent: is the right child the lighter one
            small_child = 2 * np.arange(k) + small_right
            is_small = np.zeros(2 * k, dtype=bool)
            is_small[small_child] = True
            mask = is_small[child]
            local = np.searchsorted(small_child, child[mask])
            gm, hm, cm = g[mask], h[mask], wr[mask]
            idx = ((np.arange(ma)[:, None] * k + local[None, :]) * nb + bt[:, mask]).ravel()
            Gs, Hs = _hist(idx, gm, ma, k, nb), _hist(idx, hm, ma, k, nb)
            if loss != "squared":
                Cs = _hist(idx, cm, ma, k, nb)
            G2, H2 = np.empty((2 * k, ma, nb)), np.empty((2 * k, ma, nb))
            G2[small_child], H2[small_child] = Gs, Hs
            G2[small_child ^ 1], H2[small_child ^ 1] = G - Gs, H - Hs
            if loss != "squared":
                C2 = np.empty((2 * k, ma, nb))
                C2[small_child], C2[small_child ^ 1] = Cs, C - Cs
            G, H = G2, H2
            C = C2 if loss != "squared" else H
            pos = child
        gs = np.bincount(pos, weights=g, minlength=leaves)
        hs = np.bincount(pos, weights=h, minlength=leaves)
        leaf_out[t] = -lr * gs / (hs + lam)
        node = np.zeros(n, dtype=np.int64)
        fnode = feat_out[t].astype(np.int64)
        for _ in range(depth):
            node = 2 * node + 1 + (bins_t[fnode[node], all_rows] > bin_of[node])
        pred += leaf_out[t][node - inner]
        done = t + 1
    return {"feature": feat_out[:done], "threshold": thr_out[:done], "leaf": leaf_out[:done],
            "trees": done, "cpu_seconds": time.process_time() - t0, "pred": pred}


# ------------------------------------------------------------------------------------------ post operation

def _empty_tree_extension(state, x: np.ndarray, conf: dict, anchor=None, y: np.ndarray | None = None) -> dict:
    """Extension of `state` with an empty tree ensemble and regimes fitted on training rows x.

    Anchor arrays (tree_anchor_*) are kept from an earlier tree extension of `state`; otherwise they copy the
    network of `anchor` (the round's parent, which is the official start model when trees are first attached
    in round 1)."""
    kept = {k: v.copy() for k, v in (state.extension or {}).get("fixed", {}).items() if k.startswith("tree_anchor_")}
    from .checkpoint import EXTENSION_FORMAT
    from .weights import fit_regime_cells, unified_regimes
    ext = copy.deepcopy(state.extension) if state.extension is not None else {
        "spec": {"format": EXTENSION_FORMAT, "task": state.meta["task"], "branch": None, "calibration": None,
                 "widen": None}, "params": {}, "adam_first": {}, "adam_second": {}, "fixed": {}}
    for name in [n for n in ext["fixed"] if n.startswith("tree_")]:
        del ext["fixed"][name]
    found = unified_regimes(x)
    columns = [int(c) for c in found["columns"]]
    if columns:
        cells = fit_regime_cells(x, columns, int(conf["seed"]))
        mean, scale, centers = cells["regime_mean"], cells["regime_scale"], cells["regime_centers"]
    else:
        mean, scale, centers = np.zeros(0), np.ones(0), np.zeros((1, 0))
    d = x.shape[1]
    depth = int(conf["depth"])
    ext["fixed"].update(tree_regime_mean=np.asarray(mean, np.float64), tree_regime_scale=np.asarray(scale, np.float64),
                        tree_regime_centers=np.asarray(centers, np.float64),
                        tree_feature=np.zeros((0, 2 ** depth - 1)), tree_threshold=np.zeros((0, 2 ** depth - 1)),
                        tree_leaf=np.zeros((0, 2 ** depth)))
    ext["spec"]["tree"] = {"format": TREE_FORMAT, "depth": depth, "regime_columns": columns,
                           "features": "regime_standardized_x+raw_x", "clip_units": None, "fits": []}
    k = _regime(ext["fixed"], ext["spec"]["tree"], x)
    zmean, zscale = np.zeros((len(centers), d)), np.ones((len(centers), d))
    for r in range(len(centers)):
        rows = x[k == r] if np.any(k == r) else x
        sd = rows.std(axis=0)
        zmean[r], zscale[r] = rows.mean(axis=0), np.where(sd > 1e-7, sd, 1.0)
    ext["fixed"]["tree_zmean"], ext["fixed"]["tree_zscale"] = zmean, zscale
    if conf.get("support_guard"):
        from .tree_support import distance
        ext["spec"]["tree"]["support_limit"] = max(1e-12, float(np.quantile(distance(ext["fixed"], x, k), .995)))
    if conf.get("support_guard") or conf.get("up") is not None or conf.get("down") is not None:
        if not kept:
            a = anchor if anchor is not None else state
            kept = {"tree_anchor_w1": a.trunk["w1"].copy(), "tree_anchor_b1": a.trunk["b1"].copy(),
                    "tree_anchor_w2": a.trunk["w2"].copy(), "tree_anchor_b2": a.trunk["b2"].copy(),
                    "tree_anchor_mean": a.mean.copy(), "tree_anchor_scale": a.scale.copy()}
        ext["fixed"].update(kept)
        ts = float(state.meta["target_scale"])
        ext["spec"]["tree"]["up_units"] = None if conf.get("up") is None else float(conf["up"]) / ts
        ext["spec"]["tree"]["down_units"] = None if conf.get("down") is None else float(conf["down"]) / ts
        ext["spec"]["tree"]["up"], ext["spec"]["tree"]["down"] = conf.get("up"), conf.get("down")
        ext["spec"]["tree"]["zero_units"] = -float(state.meta["target_mean"]) / ts
    if conf.get("cap_q") is not None and y is not None:
        q = float(conf["cap_q"])
        caps = np.array([np.quantile(y[k == r], q) if np.any(k == r) else np.quantile(y, q) for r in range(len(centers))])
        ext["fixed"]["tree_cap"] = (caps - float(state.meta["target_mean"])) / float(state.meta["target_scale"])
        ext["spec"]["tree"]["cap"] = q
    return ext


def predict_units(state, x: np.ndarray) -> np.ndarray:
    """Regression output in target units before the clip at 0, with the bounded tree contribution."""
    from . import forward
    x = np.asarray(x, dtype=np.float64)
    ext = state.extension
    if ext is None or not ext["spec"].get("tree"):
        return _target_units(state, x)
    _, out = forward.raw_output(_without_trees(state), x)
    out = out + output(ext, x, out)
    return out[:, 0] * state.meta["target_scale"] + state.meta["target_mean"]


def _target_units(state, x):
    from . import forward
    out = forward.model_output(state, x)[:, 0]
    return out * state.meta["target_scale"] + state.meta["target_mean"]


def _without_trees(state):
    from .checkpoint import clone_state
    s = clone_state(state)
    if s.extension is not None and s.extension["spec"].get("tree"):
        s.extension["spec"] = dict(s.extension["spec"], tree=None)
    return s


def check(op: dict, task: str) -> None:
    if task != "regression":
        raise ValueError("tree_residual is defined for regression only")
    unknown = set(op) - _KEYS
    if unknown:
        raise ValueError(f"tree_residual: unknown keys {sorted(unknown)}; supported: {sorted(DEFAULTS)}")
    conf = {**DEFAULTS, **{k: v for k, v in op.items() if k != "op"}}
    if conf["mode"] not in ("refit", "extend"):
        raise ValueError("tree_residual mode must be 'refit' or 'extend'")
    if type(conf["support_guard"]) is not bool:
        raise ValueError("tree_residual support_guard must be boolean")
    if conf["loss"] not in ("squared", "nasa"):
        raise ValueError("tree_residual loss must be 'squared' or 'nasa'")
    if not (1 <= int(conf["depth"]) <= 8 and 0 <= int(conf["rounds"]) <= 2000 and 2 <= int(conf["max_bin"]) <= 255):
        raise ValueError("tree_residual needs depth 1-8, rounds 0-2000, max_bin 2-255")
    if not (0 < float(conf["subsample"]) <= 1 and 0 < float(conf["colsample"]) <= 1 and float(conf["learning_rate"]) > 0
            and float(conf["blend"]) >= 0 and float(conf["temperature"]) > 0):
        raise ValueError("tree_residual: subsample, colsample in (0, 1]; learning_rate, temperature > 0; blend >= 0")
    for key in ("up", "down", "clip"):
        if conf[key] is not None and not float(conf[key]) >= 0:
            raise ValueError(f"tree_residual {key} must be a nonnegative number of target units")
    if conf["cap_q"] is not None and not 0 < float(conf["cap_q"]) <= 1:
        raise ValueError("tree_residual cap_q must be a quantile in (0, 1]")


def tree_residual(state, fit, weight, val, op: dict, context: dict):
    """Fit (refit) or add (extend) residual trees on the training rows; validation only picks the blend."""
    from .checkpoint import MAX_PARAMETERS, clone_state, extension_parameter_count, finalize_extension_spec, validate_state
    t0 = time.process_time()
    conf = {**DEFAULTS, **{k: v for k, v in op.items() if k != "op"}}
    record = {"post": "tree_residual", "mode": conf["mode"], "applied": False}
    ext0 = state.extension
    if ext0 is not None and ext0["spec"].get("calibration"):
        record["why"] = "not defined together with a monotone calibration"
        return state, record
    x, y = np.asarray(fit.x, dtype=np.float64), np.asarray(fit.y, dtype=np.float64)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=np.float64)
    has_trees = ext0 is not None and bool(ext0["spec"].get("tree"))
    extend = conf["mode"] == "extend" and has_trees
    if extend:
        ext = copy.deepcopy(ext0)
        conf["depth"] = int(ext["spec"]["tree"]["depth"])
        base_state = state
    else:
        ext = _empty_tree_extension(state, x, conf, anchor=context.get("parent"), y=y)
        base_state = _without_trees(state)
    ts = float(state.meta["target_scale"])
    base = predict_units(base_state, x)                # current prediction (target units, before the clip at 0)
    room = MAX_PARAMETERS - 1 - state.meta["parameter_count"] - extension_parameter_count(ext)
    per_tree = element_count(1, conf["depth"])
    max_rounds = max(0, room // per_tree)
    feats = features(ext, x)
    if conf["loss"] == "squared":
        trees = fit_trees(feats, y - base, w, conf, max_rounds=max_rounds)
    else:  # boosting on the full prediction so the asymmetric loss sees the real error
        trees = fit_trees(feats, y, w, conf, start=base, max_rounds=max_rounds)
    fx = ext["fixed"]
    old_leaf = fx["tree_leaf"]
    fx["tree_feature"] = np.concatenate((fx["tree_feature"], trees["feature"].astype(np.float64)))
    fx["tree_threshold"] = np.concatenate((fx["tree_threshold"], trees["threshold"]))
    if conf["clip"] is not None:
        ext["spec"]["tree"]["clip_units"] = float(conf["clip"]) / ts

    def attach(b):
        fx["tree_leaf"] = np.concatenate((old_leaf, trees["leaf"] * b / ts))
        finalize_extension_spec(ext)
        candidate = clone_state(state)
        candidate.extension = ext
        return candidate

    blend = float(conf["blend"])
    if conf["blend_grid"] and val is not None and len(val.y):
        scores = {}
        for b in conf["blend_grid"]:
            pv = np.maximum(0, predict_units(attach(float(b)), val.x))
            scores[float(b)] = float(np.sqrt(np.mean((pv - val.y) ** 2)))
        blend = min(scores, key=lambda b: (scores[b], -b))
        record["blend_scores"] = scores
    attach(blend)
    ext["spec"]["tree"]["fits"] = list(ext["spec"]["tree"].get("fits", [])) + [
        {"mode": conf["mode"] if extend else "refit", "trees": int(trees["trees"]), "blend": blend,
         "loss": conf["loss"], "rows": int(len(y)), "weighted": bool(np.any(w != 1.0))}]
    finalize_extension_spec(ext)
    result = clone_state(state)
    result.extension = ext
    validate_state(result)
    after = predict_units(result, x)
    record.update(applied=True, trees_added=int(trees["trees"]), trees_total=int(len(fx["tree_leaf"])),
                  blend=blend, loss=conf["loss"], elements=int(extension_parameter_count(ext)),
                  total_parameters=int(result.meta["parameter_count"] + extension_parameter_count(ext)),
                  regime_columns=ext["spec"]["tree"]["regime_columns"],
                  train_rmse_before=float(np.sqrt(np.average((np.maximum(0, base) - y) ** 2, weights=w))),
                  train_rmse_after=float(np.sqrt(np.average((np.maximum(0, after) - y) ** 2, weights=w))),
                  cpu_seconds=round(time.process_time() - t0, 3), fit_cpu_seconds=round(trees["cpu_seconds"], 3))
    if trees["trees"] < int(conf["rounds"]):
        record["note"] = f"{trees['trees']} of {conf['rounds']} trees (parameter limit or CPU budget)"
    if "support_limit" in ext["spec"]["tree"]:
        record["support_limit"] = ext["spec"]["tree"]["support_limit"]
    return result, record


# ------------------------------------------------------------------------------------------ output shift

import re as _re  # noqa: E402

# Same object rule as rsi.strategy.objects.object_key (the id without its trailing counter token).
_OBJECT_TAIL = _re.compile(r"^(?P<head>.+?)[_\-./:]+[A-Za-z]{0,3}\d+$")
SHIFT_DEFAULTS = {"step": 1.0, "min_objects": 10, "cap_share": 0.1, "total_cap": 0.03, "by": "pooled", "min_rows": 100}
SHIFT_META_KEY = "rsi_shift_total_units"   # cumulative shift folded into b2 (models without a tree extension)
_SHIFT_KEYS = set(SHIFT_DEFAULTS) | {"op"}
# Reviewed limits of the output shift, applied where the operation reads its settings (and, with the same values,
# where the tools build their plans: rsi.tools.extra_c.shift_limits). A plan built any other way cannot exceed them.
SHIFT_MAX_TOTAL_CAP = 0.03       # cumulative shift, share of target_scale
SHIFT_MAX_CAP_SHARE = 0.1        # one step, share of target_scale
SHIFT_MIN_OBJECTS = 10           # arrived objects needed to estimate the offset
SHIFT_REGIME_KEY = "tree_shift_by_regime"   # threshold that allows by="regime" (off: always pooled)
REGIME_ALLOWED: bool | None = None          # tests may pin it; None reads the threshold


def regime_allowed() -> bool:
    if REGIME_ALLOWED is not None:
        return bool(REGIME_ALLOWED)
    try:
        from rsi.strategy import backend
        return bool(backend.thresholds().get(SHIFT_REGIME_KEY, False))
    except Exception:
        return False


def shift_conf(op: dict) -> tuple[dict, list]:
    """Settings of output_shift from an op dict, held inside the reviewed limits; the notes say what was cut.
    Settings inside the limits come back as they are."""
    conf = {**SHIFT_DEFAULTS, **{k: v for k, v in op.items() if k != "op"}}
    notes = []
    for key, high in (("total_cap", SHIFT_MAX_TOTAL_CAP), ("cap_share", SHIFT_MAX_CAP_SHARE)):
        if float(conf[key]) > high:
            notes.append(f"{key} {conf[key]} cut to {high}")
            conf[key] = high
    if int(conf["min_objects"]) < SHIFT_MIN_OBJECTS:
        notes.append(f"min_objects {conf['min_objects']} raised to {SHIFT_MIN_OBJECTS}")
        conf["min_objects"] = SHIFT_MIN_OBJECTS
    if conf["by"] == "regime" and not regime_allowed():
        notes.append(f"by regime needs threshold {SHIFT_REGIME_KEY}; estimated pooled")
        conf["by"] = "pooled"
    return conf, notes


def object_key(identifier) -> str:
    match = _OBJECT_TAIL.match(str(identifier))
    return match.group("head") if match else str(identifier)


def shift_estimate(pred: np.ndarray, y: np.ndarray, ids) -> dict:
    """Row-weighted mean error (prediction - target) and its object-clustered standard error."""
    e = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    keys = np.array([object_key(i) for i in ids], dtype=object)
    objects = sorted(set(keys.tolist()))
    means = np.array([e[keys == k].mean() for k in objects])
    se = float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else float("inf")
    b = float(e.mean())
    return {"objects": len(objects), "rows": int(len(e)), "b_hat": b, "se": se,
            "s": float(b * b / (b * b + se * se)) if np.isfinite(se) and (b * b + se * se) > 0 else 0.0}


def check_shift(op: dict, task: str) -> None:
    if task != "regression":
        raise ValueError("output_shift is defined for regression only")
    unknown = set(op) - _SHIFT_KEYS
    if unknown:
        raise ValueError(f"output_shift: unknown keys {sorted(unknown)}; supported: {sorted(SHIFT_DEFAULTS)}")
    conf = {**SHIFT_DEFAULTS, **{k: v for k, v in op.items() if k != "op"}}
    if not (0.0 <= float(conf["step"]) <= 1.0 and int(conf["min_objects"]) >= 2 and 0.0 <= float(conf["cap_share"]) <= 1.0
            and 0.0 <= float(conf["total_cap"]) <= 1.0 and int(conf["min_rows"]) >= 1):
        raise ValueError("output_shift needs step in [0, 1], min_objects >= 2, cap_share and total_cap in [0, 1], "
                         "min_rows >= 1")
    if conf["by"] not in ("pooled", "regime"):
        raise ValueError("output_shift by must be 'pooled' or 'regime'")


def shift_total(state) -> float:
    """Pooled cumulative output shift of a model in network units (tree extension spec "shift_units", else the b2
    metadata record). The per-regime array tree_shift_by_regime comes on top of it: see regime_totals."""
    ext = state.extension
    if ext is not None and ext["spec"].get("tree"):
        return float(ext["spec"]["tree"].get("shift_units") or 0.0)
    return float(state.meta.get(SHIFT_META_KEY) or 0.0)


def regime_totals(state) -> np.ndarray | None:
    """Cumulative shift per regime in network units (pooled shift plus the regime's own entry), or None when the
    model has no per-regime shift."""
    ext = state.extension
    if ext is None or not ext["spec"].get("tree") or ext["fixed"].get("tree_shift_by_regime") is None:
        return None
    return shift_total(state) + np.asarray(ext["fixed"]["tree_shift_by_regime"], dtype=np.float64)


def shift_amount(state, est: dict, conf: dict) -> dict:
    """Shift of one step in target units from an estimate: the full shift -b_hat bounded to +-cap_share x
    target_scale and to the room left under +-total_cap x target_scale, then scaled by step."""
    ts = float(state.meta["target_scale"])
    limit = float(conf["cap_share"]) * ts
    total_limit = float(conf["total_cap"]) * ts
    so_far = shift_total(state) * ts
    full = float(np.clip(-est["b_hat"], -limit, limit))
    per_regime = regime_totals(state)
    if per_regime is None:
        full = float(np.clip(so_far + full, -total_limit, total_limit) - so_far)
    else:
        # A pooled step moves every regime: it must keep each regime's cumulative shift inside the limit.
        totals = per_regime * ts
        low, high = -total_limit - float(totals.min()), total_limit - float(totals.max())
        # cut towards 0 only: a step never turns into a shift of the other sign
        full = max(0.0, min(full, high)) if full > 0 else min(0.0, max(full, low))
        so_far = float(totals[np.argmax(np.abs(totals))])
    return {"nominal_delta": -float(conf["step"]) * est["b_hat"], "delta": float(conf["step"]) * full,
            "delta_limit": limit, "total_limit": total_limit, "shift_before": so_far}


def arrived_rows(data):
    """(x, y, ids) of the training rows of objects that arrived after the first stage (Dataset.group > 0)."""
    arrived = np.asarray(data.group) > 0
    idx = np.flatnonzero(arrived)
    return (np.asarray(data.x, dtype=np.float64)[idx], np.asarray(data.y, dtype=np.float64)[idx],
            [data.ids[i] for i in idx])


def regime_shift_plan(state, x, y, ids, conf: dict) -> dict | None:
    """Per-regime shift of one step (target units). Each regime of the tree extension with at least min_objects
    arrived objects and min_rows rows gets -step x its own bounded mean error; the step limit and the cumulative
    limit hold per regime (the cumulative shift of regime r is the pooled shift plus its own entry). Other regimes
    keep their shift. None without a tree extension (the regimes come from it)."""
    ext = state.extension
    if ext is None or not ext["spec"].get("tree"):
        return None
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    n_regimes = len(fixed["tree_zmean"])
    ts = float(state.meta["target_scale"])
    limit, total_limit = float(conf["cap_share"]) * ts, float(conf["total_cap"]) * ts
    current = fixed.get("tree_shift_by_regime")
    current = np.zeros(n_regimes) if current is None else np.asarray(current, dtype=np.float64)
    pooled = float(spec.get("shift_units") or 0.0)
    pred = np.maximum(0, predict_units(state, x))
    k = _regime(fixed, spec, x)
    keys = np.array([object_key(i) for i in ids], dtype=object)
    delta = np.zeros(n_regimes)
    regimes = []
    for r in range(n_regimes):
        m = k == r
        so_far = (pooled + current[r]) * ts
        item = {"regime": r, "rows": int(m.sum()), "objects": int(len(set(keys[m].tolist()))) if m.any() else 0,
                "shift_before": round(so_far, 6)}
        if item["objects"] >= int(conf["min_objects"]) and item["rows"] >= int(conf["min_rows"]):
            est = shift_estimate(pred[m], y[m], [ids[i] for i in np.flatnonzero(m)])
            full = float(np.clip(-est["b_hat"], -limit, limit))
            full = float(np.clip(so_far + full, -total_limit, total_limit) - so_far)
            delta[r] = float(conf["step"]) * full
            item.update(b_hat=round(est["b_hat"], 6), se=round(est["se"], 6), delta=round(delta[r], 6),
                        shift_after=round(so_far + delta[r], 6))
        else:
            item["why"] = "too few arrived objects or rows; shift kept"
        regimes.append(item)
    return {"delta_by_regime": delta, "regimes": regimes, "delta_limit": limit, "total_limit": total_limit,
            "delta": float(np.max(np.abs(delta))) if len(delta) else 0.0}


def regime_bias(state, x, y, ids, pred) -> list | None:
    """Per-regime mean error of the model on the arrived training rows (objects, rows, b_hat, se); None without a
    tree extension. A record for reading how the new objects are offset in each operating regime."""
    ext = state.extension
    if ext is None or not ext["spec"].get("tree"):
        return None
    fixed, spec = ext["fixed"], ext["spec"]["tree"]
    k = _regime(fixed, spec, x)
    out = []
    for r in range(len(fixed["tree_zmean"])):
        m = k == r
        if not m.any():
            out.append({"regime": r, "rows": 0, "objects": 0})
            continue
        est = shift_estimate(pred[m], y[m], [ids[i] for i in np.flatnonzero(m)])
        out.append({"regime": r, "rows": est["rows"], "objects": est["objects"], "b_hat": round(est["b_hat"], 6),
                    "se": round(est["se"], 6) if np.isfinite(est["se"]) else None})
    return out


def planned_shift(state, data, op: dict) -> dict | None:
    """What output_shift would do for this parent and these training rows (None: no arrived rows, or no regimes
    to shift by). "delta" is the pooled shift, or the largest per-regime shift in absolute value."""
    conf, _ = shift_conf(op)
    x, y, ids = arrived_rows(data)
    if not len(y):
        return None
    if conf["by"] == "regime":
        return regime_shift_plan(state, x, y, ids, conf)
    est = shift_estimate(np.maximum(0, predict_units(state, x)), y, ids)
    return {**est, **shift_amount(state, est, conf)}


def output_shift(state, fit, weight, val, op: dict, context: dict):
    """Shift the regression output by -step x the mean error of the model on the training rows of the objects that
    arrived after the first stage (Dataset.group > 0), rows weighted. The full shift -b_hat is bounded to
    +-cap_share x target_scale and to the room left under +-total_cap x target_scale for the cumulative shift of the
    model; the step (1 full, 0.5 half) scales the bounded amount.

    The rationale is a whole-object offset: new objects as a group sit above or below what the model predicts.
    With a tree extension the shift is stored in its spec ("shift_units") and added after the tree bounds, so the
    bounds move with it; without one it is folded into the output bias b2 (the model stays the official network).
    Validation rows are not used here; they only measure the candidate."""
    from .checkpoint import clone_state, finalize_extension_spec, validate_state
    conf, limited = shift_conf(op)
    record = {"post": "output_shift", "applied": False, "step": float(conf["step"])}
    if limited:
        record["limits"] = limited        # settings beyond the reviewed limits were cut
    arrived = np.asarray(fit.group) > 0
    if not arrived.any():
        record["why"] = "no training rows of arrived objects"
        return state, record
    x = np.asarray(fit.x, dtype=np.float64)[arrived]
    y = np.asarray(fit.y, dtype=np.float64)[arrived]
    ids = [fit.ids[i] for i in np.flatnonzero(arrived)]
    before = np.maximum(0, predict_units(state, x))
    est = shift_estimate(before, y, ids)
    record.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in est.items()})
    if conf["by"] == "regime":
        return _output_shift_by_regime(state, x, y, ids, before, conf, record)
    by_regime = regime_bias(state, x, y, ids, before)
    if by_regime is not None:
        record["regime_bias"] = by_regime           # read-out only: the pooled shift does not use it
    if est["objects"] < int(conf["min_objects"]):
        record["why"] = f"{est['objects']} arrived objects, fewer than {int(conf['min_objects'])}"
        return state, record
    ts = float(state.meta["target_scale"])
    # The full shift is cut to the step limit and to the room left under the cumulative limit; the step then
    # scales that amount, so a half step stays half of what a full step may do (also when the limits bind).
    amount = shift_amount(state, est, conf)
    limit, total_limit, so_far, delta = amount["delta_limit"], amount["total_limit"], amount["shift_before"], amount["delta"]
    record.update(nominal_delta=round(amount["nominal_delta"], 6), shift_before=round(so_far, 6),
                  total_limit=round(total_limit, 6))
    if abs(delta) < 1e-9:
        record["why"] = "the cumulative shift is at its limit"
        return state, record
    result = clone_state(state)
    ext = result.extension
    if ext is not None and ext["spec"].get("tree"):
        ext["spec"]["tree"]["shift_units"] = float(ext["spec"]["tree"].get("shift_units") or 0.0) + delta / ts
        finalize_extension_spec(ext)
        where = "tree extension (after the bounds)"
    else:
        result.trunk["b2"] = result.trunk["b2"] + delta / ts
        result.meta[SHIFT_META_KEY] = float(result.meta.get(SHIFT_META_KEY) or 0.0) + delta / ts
        where = "output bias b2"
    validate_state(result)
    after = np.maximum(0, predict_units(result, x))
    record.update(applied=True, delta=round(delta, 6), delta_limit=round(limit, 6), where=where,
                  shift_after=round(so_far + delta, 6), mean_rise=round(float(np.mean(after - before)), 6),
                  rise_share=round(float(np.mean(after - before)) / delta, 4) if delta else None)
    return result, record


def _output_shift_by_regime(state, x, y, ids, before, conf, record):
    from .checkpoint import clone_state, finalize_extension_spec, validate_state
    record["by"] = "regime"
    plan = regime_shift_plan(state, x, y, ids, conf)
    if plan is None:
        record["why"] = "shift by regime needs a tree extension (its regimes)"
        return state, record
    record.update(regimes=plan["regimes"], delta_limit=round(plan["delta_limit"], 6),
                  total_limit=round(plan["total_limit"], 6))
    delta = plan["delta_by_regime"]
    if not np.any(np.abs(delta) > 1e-9):
        record["why"] = "no regime to shift (evidence too thin or cumulative limit reached)"
        return state, record
    ts = float(state.meta["target_scale"])
    result = clone_state(state)
    fixed = result.extension["fixed"]
    old = fixed.get("tree_shift_by_regime")
    old = np.zeros(len(delta)) if old is None else np.asarray(old, dtype=np.float64)
    fixed["tree_shift_by_regime"] = old + delta / ts
    finalize_extension_spec(result.extension)
    validate_state(result)
    after = np.maximum(0, predict_units(result, x))
    record.update(applied=True, where="tree extension, per regime (after the bounds)",
                  delta_by_regime=[round(float(v), 6) for v in delta],
                  shift_by_regime=[round(float(v) * ts, 6) for v in fixed["tree_shift_by_regime"]],
                  mean_rise=round(float(np.mean(after - before)), 6))
    return result, record


from .postops import register  # noqa: E402

register("tree_residual", tree_residual, check)
register("output_shift", output_shift, check_shift)
