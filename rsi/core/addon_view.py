"""Class-probability heads on derived feature views (extension prefix ``view_``). NumPy only.

The network's class probabilities p are changed by two zero-start parts:

* full head: p <- (1 - c_full) * p + c_full * q, q = posterior of a shrinkage LDA over all classes;
* pair head: for one class pair (a, b) the pair's mass m = p_a + p_b is re-split,
  p_a <- (1 - share) * p_a + share * m * (1 - r), p_b <- (1 - share) * p_b + share * m * r,
  r = sigmoid(binary LDA log odds of b vs a), on rows whose top class is in the pair and whose top two are the
  pair (or m >= 0.75), kept only when the new top class is still in the pair.

With c_full = share = 0 ``apply`` returns its input unchanged. The views come from the block structure of the
columns, found from the training rows (``detect_blocks``: equal-length sensor blocks, found from the periodicity
of per-column statistics): ``slog`` = arcsinh(x / s_k); ``within`` = log|x| minus its block mean (all
within-block log ratios) plus its mean over blocks; ``cross`` = log|x| minus its mean over blocks at the same
position (a gain shared by all blocks cancels). s_k and the log floor come from the median |x| at block position k.

Training entry: post operation ``view_heads`` (rsi.core.postops). Heads are fitted on the training rows only;
the validation rows choose the pair, the views, the two shrinkages and both coefficients. A setting is measured
on up to four sheets and the mean of their macro F1 decides: the validation rows as they are; the same rows with
the measured per-stage shift between older and newer rows continued by half a stage and a stage (``trend``); the
same rows with a random gain per block (``gain``); and a replay of every later stage, heads fitted on the rows
before it and examined with the parent's network on that stage's validation rows (``forward``; op ``"forward":
"unseen"`` replays only the stages whose training rows are all flagged new, i.e. the current stage). The objects a
model meets next have drifted further than the rows at hand, and a setting that only fits the rows at hand loses
there (results/rsi/findings.md sections 25 and 26; scripts/experiments/lab_a_drift.py).

Settings that bring more than OLD_CAP times the parent's errors on validation rows of earlier stages are left
out while another setting remains (the decision table blocks such a candidate anyway). Between arrivals the
parent's setting is kept and only refitted; at an arrival it is replaced only by a setting whose value is higher
by SWITCH_MARGIN, and the parent's pair stays while it has PAIR_KEEP of the top pair's confusions. Ties keep the
parent's choice, then the smaller coefficients. Arrays live in ext["fixed"] (float64), settings in
ext["spec"]["view"]. Prototype and evidence of the views: scripts/experiments/lab_a_core.py,
data/raw/handoff_20261128/ws_a_findings.md.

``{"op": "view_heads", "keep": true}`` refits the parent's setting on the training rows whatever the stage: no
choice, no stress sheets, and the stored ``stage`` stays the parent's, so the next ``view_heads`` candidate of a
new stage still chooses afresh (threshold refresh_heads appends it to the other candidates, rsi.strategy.race).
The arrays depend on the training rows and the setting only; the network enters the choice, not the fit.

A class that skips stages (keys default off; data/raw/handoff_20261128/ws_rsi10_absent.md): ``absent_shift``
moves the training rows of a class whose last training stage lies ``absent_gap`` or more stages back along the
measured shift of the other classes before the heads are fitted (``_absent_rows``); ``prior_power`` multiplies the
fused probabilities by w_c = (p_recent(c) / p_train(c)) ** power, recent rows being the latest stage's rows or, at
stage 0, the validation objects without a training row (``_class_prior``; ``prior_power_first``, ``prior_alpha``,
``prior_classes``, ``prior_min_rows``), stored as ``view_prior`` and applied on every prediction path.
``prior_classes: "vanished"`` (``_vanished_prior``; ``prior_ratio``, ``prior_expect``, ``prior_floor``, ``prior_soft``,
``prior_vanish_later``) masks a class whose expected rows among the first stage's unseen validation objects are
enough and that holds below a share of them; later rounds keep the parent's mask until the class is back at scale.
``row_weights: false`` fits the heads without the plan's row weights.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

LOG_FLOOR = 0.01           # log floor at block position k: LOG_FLOOR * median |x_k|
SHRINK = 0.2
PAIR_VIEWS = (("cross",), ("within",), ("within", "cross"))
FULL_VIEWS = ("slog", "slog+cross")
SHRINKS = (0.2, 0.5)       # the full head and the pair head take their shrinkage from this grid independently
C_FULL = (0.0, 0.25, 0.5, 0.75)
SHARES = (0.0, 0.4, 0.6, 0.75, 0.9)
GAIN_SIGMA = 0.3           # gain copies: every block gets its own log-normal gain of this spread
GAIN_DRAWS = 8             # gain copies of the validation rows (0: none)
TREND_STEPS = (0.5, 1.0)   # trend copies: the measured shift is continued by these factors
TREND_MIN_ROWS = 10        # rows a class needs on both sides to count in the measured shift
FORWARD_MIN_ROWS = 8       # validation rows of later stages needed before the forward replay counts
OLD_CAP = 2.0              # errors on validation rows of earlier stages: at most this multiple of the parent's
SWITCH_MARGIN = 0.01       # another setting replaces the parent's only when its value is higher by this much
PAIR_KEEP = 0.5            # the parent's pair stays while it has at least this share of the top pair's confusions
MIN_FIT_ROWS = 20          # fewer training rows: nothing is refitted
MIN_PAIR_ROWS = 3          # rows per class needed for a pair head
GATE_MASS = 0.75
ABSENT_GAP = 1             # op absent_shift: a class whose last training stage lies this many stages back is moved
PRIOR_ALPHA = 1.0          # op prior_power: pseudo-count per class in both class shares
PRIOR_MIN_ROWS = 20        # op prior_power: recent rows needed before a prior is set
PRIOR_RATIO = 0.05         # prior_classes "vanished": a stage holds a class at scale with k >= this * expected rows
PRIOR_EXPECT = 20.0        # prior_classes "vanished": expected rows of the window needed before a class is masked
PRIOR_FLOOR = 0.0          # prior_classes "vanished": factor of a vanished class (0: never predicted)
HEAD_KEYS = ("mu", "sd", "coef", "bias")
MAX_PARAMETERS = 100_000


# ------------------------------------------------------------------ structure and views

def column_descriptors(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    med = np.maximum(np.median(a, 0), 1e-12)
    s = np.arcsinh(x / med)
    d = np.stack([np.log(med), (x < 0).mean(0), np.quantile(s, .75, 0) - np.quantile(s, .25, 0),
                  np.log(a.std(0) / np.maximum(a.mean(0), 1e-12) + 1e-12)], 1)
    return (d - d.mean(0)) / np.maximum(d.std(0), 1e-12)


def periodicity(x: np.ndarray) -> dict:
    """Block length L -> mean variance of the column descriptors over blocks at the same position."""
    d = x.shape[1]
    D = column_descriptors(x)
    out = {}
    for L in range(2, d // 2 + 1):
        if d % L == 0:
            pos = np.arange(d) % L
            out[L] = float(np.mean([D[pos == k].var(0).mean() for k in range(L)]))
    return out


def detect_blocks(x: np.ndarray, level: float = 0.6, drop: float = 0.6):
    """Smallest L whose descriptor variance is <= level and <= drop * the smallest value of the shorter
    candidates; None when no length qualifies."""
    if len(x) < 4:
        return None
    previous = 1.0
    prof = periodicity(x)
    for L in sorted(prof):
        if prof[L] <= level and prof[L] <= drop * previous:
            return L
        previous = min(previous, prof[L])
    return None


def view_fixed(x: np.ndarray, L: int) -> dict:
    med = np.maximum(np.median(np.abs(x.reshape(len(x), -1, L)), axis=(0, 1)), 1e-12)
    return {"L": int(L), "scale": 0.1 * med, "floor": LOG_FLOOR * med}


def make_view(x: np.ndarray, view: str, fx: dict) -> np.ndarray:
    n = len(x)
    t = x.reshape(n, -1, fx["L"])
    parts = []
    g = None
    for name in view.split("+"):
        if name == "slog":
            parts.append(np.arcsinh(t / fx["scale"]).reshape(n, -1))
            continue
        if g is None:
            g = np.log(np.abs(t) + fx["floor"])
        if name == "within":
            w = g - g.mean(axis=2, keepdims=True)
            parts += [w.reshape(n, -1), w.mean(axis=1)]
        elif name == "cross":
            parts.append((g - g.mean(axis=1, keepdims=True)).reshape(n, -1))
        else:
            raise ValueError(f"unknown view {name!r}")
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


# ------------------------------------------------------------------ heads

def fit_lda(z, y, n_classes, shrink=SHRINK, weight=None) -> dict:
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    mu = np.average(z, 0, w)
    sd = np.maximum(np.sqrt(np.average((z - mu) ** 2, 0, w)), 1e-5)
    s = (z - mu) / sd
    present = [c for c in range(n_classes) if np.any(y == c)]
    centers = np.zeros((n_classes, s.shape[1]))
    for c in present:
        centers[c] = np.average(s[y == c], 0, w[y == c])
    r = (s - centers[y]) * np.sqrt(w)[:, None]
    cov = r.T @ r / max(w.sum() - len(present), 1.0)
    cov = (1 - shrink) * cov + shrink * max(np.trace(cov) / len(cov), 1e-8) * np.eye(len(cov))
    coef = np.linalg.solve(cov, centers.T)
    bias = -0.5 * np.sum(centers * coef.T, axis=1)
    bias[[c for c in range(n_classes) if c not in present]] = -1e3
    return {"mu": mu, "sd": sd, "coef": coef, "bias": bias}


def lda_scores(z, h) -> np.ndarray:
    v = ((z - h["mu"]) / h["sd"]) @ h["coef"] + h["bias"]
    v = v - v.max(1, keepdims=True)
    return v - np.log(np.exp(v).sum(1, keepdims=True))


def _softmax(v):
    v = v - v.max(1, keepdims=True)
    e = np.exp(v)
    return e / e.sum(1, keepdims=True)


def _sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -40, 40)))


def fuse(p, full_logp, c_full, pair, pair_s, share, gate=True, prior=None) -> np.ndarray:
    """p: network probabilities; returns p unchanged (same object) when both coefficients are 0 and there is no
    prior. ``prior`` (op prior_power): per-class factors applied to the fused probabilities, then renormalised."""
    if not c_full and not share:
        return p if prior is None else _with_prior(np.asarray(p, dtype=np.float64), prior, p)
    out = np.array(p, dtype=np.float64, copy=True)
    if c_full:
        out = (1 - c_full) * out + c_full * _softmax(full_logp)
    if share and pair is not None:
        a, b = int(pair[0]), int(pair[1])
        q = _sigmoid(pair_s)
        m = out[:, a] + out[:, b]
        r = out.copy()
        r[:, a] = (1 - share) * out[:, a] + share * m * (1 - q)
        r[:, b] = (1 - share) * out[:, b] + share * m * q
        if gate:
            top2 = np.argsort(out, 1)[:, -2:]
            g = np.isin(out.argmax(1), [a, b]) & (((top2 == a).any(1) & (top2 == b).any(1)) | (m >= GATE_MASS))
            g &= np.isin(r.argmax(1), [a, b])
            r = np.where(g[:, None], r, out)
        out = r
    return _legal_rows(out, None, p) if prior is None else _with_prior(out, prior, p)


def _with_prior(p, prior, net=None) -> np.ndarray:
    """Fused probabilities times the class factors, renormalised; rows without mass left on the allowed classes
    (``_legal_rows``) get a legal distribution instead of 0 / 0."""
    out = p * np.asarray(prior, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = out / out.sum(1, keepdims=True)
    return _legal_rows(out, prior, p if net is None else net)


def _legal_rows(out, prior, net) -> np.ndarray:
    """Every row a finite distribution on the allowed classes (factor > 0; all classes without a prior). A row that
    is not (non-finite values, or no positive mass: a mask on the classes that took all the probability, down to
    underflow) is replaced by the network probabilities ``net`` on the allowed classes, renormalised, or by the
    uniform distribution on them when those are not usable either. Rows that are already legal stay bit for bit;
    the batch and the single-row path both go through here (ws_rsi10_vanish.md, hardening)."""
    total = out.sum(1)
    bad = ~np.isfinite(total) | (total <= 0) | ~np.all(np.isfinite(out), axis=1)
    if not bad.any():
        return out
    allowed = np.ones(out.shape[1], dtype=bool) if prior is None else np.asarray(prior, dtype=np.float64) > 0
    if not allowed.any():
        allowed[:] = True
    out = np.array(out, dtype=np.float64, copy=True)
    net = None if net is None else np.asarray(net, dtype=np.float64)
    for i in np.flatnonzero(bad):
        q = np.zeros(out.shape[1])
        if net is not None and np.all(np.isfinite(net[i])):
            q = np.where(allowed, np.maximum(net[i], 0.0), 0.0)
        if not q.sum() > 0:
            q = allowed.astype(np.float64)
        out[i] = q / q.sum()
    return out


def _gate_rows(out, top, pair):
    """Rows on which the pair head may act (the first two conditions of ``fuse``): (rows, their probabilities,
    their pair mass)."""
    a, b = int(pair[0]), int(pair[1])
    rows = np.flatnonzero((top == a) | (top == b))
    sub = out[rows]
    m = sub[:, a] + sub[:, b]
    rest = sub.copy()
    rest[np.arange(len(rows)), top[rows]] = -1.0
    second = rest.argmax(1)
    keep = (second == a) | (second == b) | (m >= GATE_MASS)
    return rows[keep], sub[keep], m[keep]


def _pair_hat(top, rows, sub, m, pair, q, share, prior=None, base=None):
    """Classes after the pair head on the rows of ``_gate_rows``; equals fuse(...).argmax(1) without building
    the whole probability table (the selection loop asks for hundreds of settings). With ``prior``, ``base`` is
    the argmax of the probabilities before the pair head times the prior, and the rows the pair head changes are
    ranked after the prior as well."""
    a, b = int(pair[0]), int(pair[1])
    r = sub.copy()
    r[:, a] = (1 - share) * sub[:, a] + share * m * (1 - q[rows])
    r[:, b] = (1 - share) * sub[:, b] + share * m * q[rows]
    am = r.argmax(1)
    ok = (am == a) | (am == b)
    if prior is None:
        hat = top.copy()
        hat[rows[ok]] = am[ok]
        return hat
    hat = base.copy()
    hat[rows[ok]] = (r[ok] * prior).argmax(1)
    return hat


def _head(arrays: dict, prefix: str) -> dict:
    return {k: arrays[f"{prefix}_{k}"] for k in HEAD_KEYS}


# Single-row path (the prediction process reads one sample at a time). Every view is linear in two elementwise
# transforms of the row, a = arcsinh(x / scale) and g = log(|x| + floor); standardisation and the head coefficients
# fold into one matrix per transform, so a row costs two transforms and a few products instead of the reshapes,
# means and concatenations of the batch path. Same arithmetic up to rounding (tests compare both paths).
_PREPARED: dict = {}


def _view_maps(view: str, D: int, L: int) -> tuple[np.ndarray, np.ndarray]:
    """(Ma, Mg) with make_view(x) == a @ Ma + g @ Mg for one row; columns follow the order of make_view."""
    S = D // L
    eye = np.eye(D)
    blocks_a, blocks_g = [], []
    for name in view.split("+"):
        if name == "slog":
            blocks_a.append(eye)
            blocks_g.append(np.zeros((D, D)))
            continue
        if name == "within":
            within = eye - np.kron(np.eye(S), np.full((L, L), 1.0 / L))        # g minus its mean inside the block
            sensors = np.kron(np.full((S, 1), 1.0 / S), np.eye(L))            # mean over the blocks, per position
            for part in (within, within @ sensors):
                blocks_a.append(np.zeros((D, part.shape[1])))
                blocks_g.append(part)
        elif name == "cross":
            blocks_a.append(np.zeros((D, D)))
            blocks_g.append(eye - np.kron(np.full((S, S), 1.0 / S), np.eye(L)))   # g minus its mean over the blocks
        else:
            raise ValueError(f"unknown view {name!r}")
    return np.concatenate(blocks_a, axis=1), np.concatenate(blocks_g, axis=1)


def _folded(view: str, head: dict, D: int, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Wa, Wg, b) with ((make_view(x) - mu) / sd) @ coef + bias == a @ Wa + g @ Wg + b for one row."""
    ma, mg = _view_maps(view, D, L)
    w = head["coef"] / head["sd"][:, None]
    return ma @ w, mg @ w, head["bias"] - (head["mu"] / head["sd"]) @ head["coef"]


def _prepared(ext: dict, D: int) -> dict:
    arrays = ext["fixed"]
    hit = _PREPARED.get(id(arrays))
    if hit is not None and hit["arrays"] is arrays and hit["D"] == D:
        return hit
    spec = ext["spec"]["view"]
    L = int(spec["L"])
    c_full, share = float(spec.get("c_full", 0.0)), float(spec.get("share", 0.0))
    out = {"arrays": arrays, "D": D, "c_full": c_full, "share": share, "gate": bool(spec.get("gate", True)),
           "inv_scale": np.tile(1.0 / np.asarray(arrays["view_scale"], float), D // L),
           "floor": np.tile(np.asarray(arrays["view_floor"], float), D // L), "full": None, "pair": None,
           "prior": _prior_of(ext)}
    if c_full:
        out["full"] = _folded(spec["full_view"], _head(arrays, "view_full"), D, L)
    if share and spec.get("pair"):
        wa, wg, bias = np.zeros(D), np.zeros(D), 0.0
        views = list(spec["pair_views"])
        for j, view in enumerate(views):          # the two-class log-odds: the normalisation of lda_scores cancels
            fa, fg, fb = _folded(view, _head(arrays, f"view_pair_{j}"), D, L)
            wa += fa[:, 1] - fa[:, 0]
            wg += fg[:, 1] - fg[:, 0]
            bias += float(fb[1] - fb[0])
        out["pair"] = (int(spec["pair"][0]), int(spec["pair"][1]), wa / len(views), wg / len(views), bias / len(views))
    out["need_a"] = bool((out["full"] is not None and np.any(out["full"][0])) or (out["pair"] and np.any(out["pair"][2])))
    _PREPARED.clear()                             # one model per prediction process
    _PREPARED[id(arrays)] = out
    return out


def _apply_one(ext: dict, x: np.ndarray, proba: np.ndarray) -> np.ndarray:
    row = x[0]
    c = _prepared(ext, len(row))
    g = np.log(np.abs(row) + c["floor"])
    a = np.arcsinh(row * c["inv_scale"]) if c["need_a"] else None
    out = np.array(proba[0], dtype=np.float64, copy=True)
    if c["full"] is not None:
        wa, wg, bias = c["full"]
        v = g @ wg + bias if a is None else a @ wa + g @ wg + bias
        v = np.exp(v - v.max())
        out = (1 - c["c_full"]) * out + c["c_full"] * (v / v.sum())
    if c["pair"] is not None:
        ia, ib, wa, wg, bias = c["pair"]
        s = float(g @ wg + bias) if a is None else float(a @ wa + g @ wg + bias)
        q = 1.0 / (1.0 + np.exp(-min(40.0, max(-40.0, s))))
        share = c["share"]
        m = out[ia] + out[ib]
        r = out.copy()
        r[ia] = (1 - share) * out[ia] + share * m * (1 - q)
        r[ib] = (1 - share) * out[ib] + share * m * q
        take = True
        if c["gate"]:
            order = np.argsort(out)
            top = int(out.argmax())
            both = (order[-1] in (ia, ib)) and (order[-2] in (ia, ib)) and order[-1] != order[-2]
            take = top in (ia, ib) and (both or m >= GATE_MASS) and int(r.argmax()) in (ia, ib)
        if take:
            out = r
    if c["prior"] is not None:
        return _with_prior(out[None, :], c["prior"], proba[:1])
    return _legal_rows(out[None, :], None, proba[:1])


def _prior_of(ext: dict):
    """The stored class prior (op prior_power) or None."""
    if not ext["spec"]["view"].get("prior"):
        return None
    return np.asarray(ext["fixed"]["view_prior"], dtype=np.float64)


def apply(ext: dict, x: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Network class probabilities -> probabilities with the stored heads; identity when both coefficients are 0
    and no class prior is stored."""
    spec = ext["spec"].get("view")
    if not spec:
        return proba
    c_full, share = float(spec.get("c_full", 0.0)), float(spec.get("share", 0.0))
    prior = _prior_of(ext)
    if not c_full and not share and prior is None:
        return proba
    arrays = ext["fixed"]
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 1 and x.shape[1] % int(spec["L"]) == 0:
        return _apply_one(ext, x, np.asarray(proba, dtype=np.float64))
    fx = {"L": int(spec["L"]), "scale": arrays["view_scale"], "floor": arrays["view_floor"]}
    full = lda_scores(make_view(x, spec["full_view"], fx), _head(arrays, "view_full")) if c_full else None
    pair, s = None, None
    if share and spec.get("pair"):
        pair = spec["pair"]
        s = np.mean([lda_scores(make_view(x, v, fx), _head(arrays, f"view_pair_{j}")) @ np.array([-1.0, 1.0])
                     for j, v in enumerate(spec["pair_views"])], axis=0)
    return fuse(proba, full, c_full, pair, s, share, bool(spec.get("gate", True)), prior)


# ------------------------------------------------------------------ training (post operation)

def _macro_f1(y, pred, n):
    cm = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    denom = cm.sum(0) + cm.sum(1)
    f1 = 2 * np.diag(cm) / np.maximum(1, denom)
    return float(f1[denom > 0].mean())


def _pairs_by_confusion(y, pred, n):
    cm = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    sym = cm + cm.T
    out = [(int(sym[a, b]), a, b) for a, b in itertools.combinations(range(n), 2) if sym[a, b] > 0]
    return [((a, b), c) for c, a, b in sorted(out, key=lambda t: (-t[0], t[1], t[2]))]


def _strip(state):
    """State without view arrays (the extension is dropped when nothing else is left in it)."""
    from .checkpoint import clone_state, finalize_extension_spec
    result = clone_state(state)
    ext = result.extension
    if ext is None:
        return result
    ext["fixed"] = {k: v for k, v in ext["fixed"].items() if not k.startswith("view_")}
    ext["spec"]["view"] = None
    other = {k: v for k, v in ext["spec"].items()
             if k not in ("format", "task", "shapes", "trainable", "view", "adam_steps") and v}
    if not ext["params"] and not ext["fixed"] and not other:
        result.extension = None
    else:
        finalize_extension_spec(ext)
    return result


def _element_count(ext) -> int:
    if not ext:
        return 0
    return int(sum(v.size for v in ext["params"].values()) + sum(v.size for v in ext["fixed"].values()))


def _grid(op: dict, name: str, default):
    value = op.get(name)
    return default if value is None else value


def _check(op: dict, task: str) -> None:
    if task != "classification":
        raise ValueError("view_heads is defined for classification only")
    for name in ("c_full", "shares"):
        for v in op.get(name) or []:
            if not 0 <= float(v) <= 1:
                raise ValueError(f"view_heads {name} must lie in [0, 1]")
    for v in op.get("shrinks") or []:
        if not 0 < float(v) < 1:
            raise ValueError("view_heads shrinks must lie in (0, 1)")
    for pv in op.get("pair_views") or []:
        for v in (pv if isinstance(pv, (list, tuple)) else [pv]):
            if v not in ("slog", "within", "cross"):
                raise ValueError(f"unknown pair view {v!r}")
    for v in op.get("full_views") or []:
        if any(p not in ("slog", "within", "cross") for p in str(v).split("+")):
            raise ValueError(f"unknown full view {v!r}")
    for v in op.get("pair_shrinks") or []:
        if not 0 < float(v) < 1:
            raise ValueError("view_heads pair_shrinks must lie in (0, 1)")
    if op.get("gain_sigma") is not None and not 0 <= float(op["gain_sigma"]) <= 2:
        raise ValueError("view_heads gain_sigma must lie in [0, 2]")
    if op.get("gain_draws") is not None and not 0 <= int(op["gain_draws"]) <= 32:
        raise ValueError("view_heads gain_draws must lie in [0, 32]")
    for v in op.get("trend_steps") or []:
        if not 0 < float(v) <= 3:
            raise ValueError("view_heads trend_steps must lie in (0, 3]")
    if op.get("old_cap") is not None and float(op["old_cap"]) < 0:
        raise ValueError("view_heads old_cap must be 0 or more")
    if op.get("switch_margin") is not None and not 0 <= float(op["switch_margin"]) <= 1:
        raise ValueError("view_heads switch_margin must lie in [0, 1]")
    if op.get("forward") is not None and not (isinstance(op["forward"], bool) or op["forward"] == "unseen"):
        raise ValueError("view_heads forward must be true, false or 'unseen'")
    if op.get("keep") is not None and not isinstance(op["keep"], bool):
        raise ValueError("view_heads keep must be true or false")
    if op.get("pair_new") is not None and not isinstance(op["pair_new"], bool):
        raise ValueError("view_heads pair_new must be true or false")
    if op.get("pair_force") is not None and (len(op["pair_force"]) != 2 or len(set(op["pair_force"])) != 2):
        raise ValueError("view_heads pair_force must be two different classes")
    if op.get("head_new_weight") is not None and not 0 <= float(op["head_new_weight"]) <= 100:
        raise ValueError("view_heads head_new_weight must lie in [0, 100]")
    if op.get("row_weights") is not None and not isinstance(op["row_weights"], bool):
        raise ValueError("view_heads row_weights must be true or false")
    if op.get("absent_shift") is not None and not 0 <= float(op["absent_shift"]) <= 3:
        raise ValueError("view_heads absent_shift must lie in [0, 3]")
    if op.get("absent_gap") is not None and not 1 <= int(op["absent_gap"]) <= 10:
        raise ValueError("view_heads absent_gap must lie in [1, 10]")
    if op.get("prior_power") is not None and not 0 <= float(op["prior_power"]) <= 2:
        raise ValueError("view_heads prior_power must lie in [0, 2]")
    if op.get("prior_power_first") is not None and not 0 <= float(op["prior_power_first"]) <= 2:
        raise ValueError("view_heads prior_power_first must lie in [0, 2]")
    if op.get("prior_alpha") is not None and not 0 < float(op["prior_alpha"]) <= 100:
        raise ValueError("view_heads prior_alpha must lie in (0, 100]")
    if op.get("prior_classes") is not None and op["prior_classes"] not in ("all", "absent", "vanished"):
        raise ValueError("view_heads prior_classes must be 'all', 'absent' or 'vanished'")
    if op.get("prior_ratio") is not None and not 0 < float(op["prior_ratio"]) < 1:
        raise ValueError("view_heads prior_ratio must lie in (0, 1)")
    if op.get("prior_expect") is not None and not 0 < float(op["prior_expect"]) <= 10_000:
        raise ValueError("view_heads prior_expect must lie in (0, 10000]")
    if op.get("prior_floor") is not None and not 0 <= float(op["prior_floor"]) < 1:
        raise ValueError("view_heads prior_floor must lie in [0, 1)")
    if op.get("prior_vanish_later") is not None and not isinstance(op["prior_vanish_later"], bool):
        raise ValueError("view_heads prior_vanish_later must be true or false")
    if op.get("prior_soft") is not None and not isinstance(op["prior_soft"], bool):
        raise ValueError("view_heads prior_soft must be true or false")
    if op.get("prior_min_rows") is not None and not 1 <= int(op["prior_min_rows"]) <= 10_000:
        raise ValueError("view_heads prior_min_rows must lie in [1, 10000]")


def _log_shift(xa, ya, xb, yb, n, floor):
    """Class-conditional median shift of log(|x| + floor) from rows a to rows b, pooled over the classes with at
    least TREND_MIN_ROWS rows on both sides (each weighs with its smaller count). (shift, classes) or (None, k)."""
    total, weight, used = 0.0, 0.0, 0
    for c in range(n):
        a, b = xa[ya == c], xb[yb == c]
        k = min(len(a), len(b))
        if k >= TREND_MIN_ROWS:
            total = total + k * (np.median(np.log(np.abs(b) + floor), 0) - np.median(np.log(np.abs(a) + floor), 0))
            weight += k
            used += 1
    if used < 2:
        return None, used
    return total / weight, used


def _stages(data, n) -> np.ndarray:
    group = getattr(data, "group", None)
    if group is None or len(group) != n:
        return np.zeros(n, dtype=np.int64)
    return np.asarray(group, dtype=np.int64)


def _absent_rows(x, y, gf, xv, yv, gv, n, floor, step, gap):
    """Op absent_shift (M1): training rows of a class whose last training stage lies ``gap`` or more stages
    behind the latest one, moved along the measured shift of the other classes from that stage on.

    The shift is ``_log_shift`` from the training rows up to the class's last stage to the training and validation
    rows after it (the classes with rows on both sides), applied as x * exp(step * shift), the move the trend sheet
    makes. The class meets the next objects with the drift the others show; its own old rows would sit where the
    heads no longer look. Returns (rows for the head fit, {class: info}); x itself when nothing moves."""
    latest = int(gf.max(initial=0))
    out, moved, shifts = x, {}, {}
    for c in range(n):
        rows = y == c
        if not rows.any():
            continue
        last = int(gf[rows].max())
        if latest - last < gap:
            continue
        if last not in shifts:
            older, newer_f = gf <= last, gf > last
            if xv is not None:
                newer_v = gv > last
                xb, yb = np.concatenate([x[newer_f], xv[newer_v]]), np.concatenate([y[newer_f], yv[newer_v]])
            else:
                xb, yb = x[newer_f], y[newer_f]
            shifts[last] = _log_shift(x[older], y[older], xb, yb, n, floor)
        delta, used = shifts[last]
        if delta is None:
            moved[c] = {"last_stage": last, "rows": int(rows.sum()), "moved": False, "classes": used}
            continue
        if out is x:
            out = x.copy()
        out[rows] = x[rows] * np.exp(step * delta)
        moved[c] = {"last_stage": last, "rows": int(rows.sum()), "moved": True, "classes": used,
                    "shift_sd": round(float(np.std(step * delta)), 4)}
    return out, moved


def _class_prior(y, gf, yv, gv, n, stage, probe_rows, power, alpha, which, min_rows):
    """Op prior_power (M2): per-class factors w_c = (p_recent(c) / p_train(c)) ** power with ``alpha`` added to
    every class count. Recent rows: the training and validation rows of the latest stage; at stage 0 the
    validation rows of objects without a training row (``probe_rows``). ``which`` "absent": only classes without
    a recent row get a factor (at most 1), the others keep 1. (factors or None, info)."""
    if stage >= 1:
        recent = np.concatenate([y[gf == stage], yv[gv == stage] if yv is not None else np.zeros(0, np.int64)])
        source = f"stage {stage}"
    else:
        recent = yv[probe_rows] if (yv is not None and len(probe_rows)) else np.zeros(0, np.int64)
        source = "validation objects without training rows"
    info = {"source": source, "rows": int(len(recent))}
    if len(recent) < min_rows:
        info["why"] = f"{len(recent)} recent rows (need {min_rows})"
        return None, info
    k_recent, k_train = np.bincount(recent, minlength=n)[:n], np.bincount(y, minlength=n)[:n]
    p_recent = (k_recent + alpha) / (k_recent.sum() + alpha * n)
    p_train = (k_train + alpha) / (k_train.sum() + alpha * n)
    w = (p_recent / p_train) ** power
    if which == "absent":
        w = np.where(k_recent == 0, np.minimum(w, 1.0), 1.0)
    if np.allclose(w, 1.0):
        info["why"] = "every factor is 1"
        return None, info
    info.update(power=power, which=which, factors=[round(float(v), 4) for v in w],
                recent_counts=k_recent.astype(int).tolist())
    return w, info


def _vanished_prior(y, gf, yv, gv, n, stage, probe_rows, alpha, tau, expect, floor, parent_w=None, soft=None,
                    later=False):
    """prior_classes "vanished": a factor below 1 only for a class that has vanished from the objects at hand.

    Per class c, p_train(c) = (count + alpha) / (N + alpha * n) over all training rows. Walking back from the
    latest stage, the stages whose new rows (training and validation) hold c below scale (k_s < tau * e_s,
    e_s = n_s * p_train(c)) form the window; the walk stops at the first stage holding c at scale and before the
    initial rows. At stage 0 the window is the validation objects without a training row. Then:

    * the latest stage holds c at scale: "released", factor 1;
    * window e >= expect and k < tau * e, at stage 0 (or at any stage with ``later``): "vanished", factor
      ``floor`` (with ``soft``, a power, the smoothed ratio (k + alpha) / (n_w + alpha * n) / p_train(c) to that
      power instead);
    * otherwise: "kept", the parent's stored factor (1 without one, then the branch reads "present").

    New masks come only from the first stage's window by default: a class that vanishes after it still has rows
    among the old validation rows, and every candidate carrying a new mask would be blocked there by the decision
    table, so the parent could no longer be replaced (ws_rsi10_vanish.md section 5.2). ``later`` (op
    prior_vanish_later) lets later stages add masks as well.

    Returns (factors or None when all are 1, info)."""
    k_train = np.bincount(y, minlength=n)[:n]
    p_train = (k_train + alpha) / (k_train.sum() + alpha * n)
    if yv is None or gv is None:
        yv, gv = np.zeros(0, np.int64), np.zeros(0, np.int64)
    w, per = np.ones(n), {}
    for c in range(n):
        if stage >= 1:
            latest = int(np.sum(np.concatenate([y[gf == stage], yv[gv == stage]]) == c))
            windows, walked, released = [], [], False
            for s in range(stage, 0, -1):
                rows = np.concatenate([y[gf == s], yv[gv == s]])
                if np.sum(rows == c) >= tau * len(rows) * p_train[c] and len(rows):
                    released = s == stage
                    break
                windows.append(rows)
                walked.append(s)
            window = np.concatenate(windows) if windows else np.zeros(0, np.int64)
        else:
            window = yv[probe_rows] if len(probe_rows) else np.zeros(0, np.int64)
            walked = ["objects without training rows"] if len(window) else []
            released = False
            latest = int(np.sum(window == c))
        nw, k = int(len(window)), int(np.sum(window == c))
        e = nw * float(p_train[c])
        if stage == 0 and nw and k >= tau * e:
            state = "present"
        elif released:
            state = "released"
        elif e >= expect and k < tau * e and (later or stage == 0):
            state = "vanished"
            w[c] = floor if soft is None else float(((k + alpha) / (nw + alpha * n) / p_train[c]) ** soft)
        else:
            state = "kept" if parent_w is not None and parent_w[c] != 1.0 else "present"   # 1 without one
            if parent_w is not None:
                w[c] = float(parent_w[c])
        per[c] = {"latest": latest, "n": nw, "k": k, "e": round(e, 2), "ratio": None if e == 0 else round(k / e, 4),
                  "stages": walked, "state": state, "factor": round(float(w[c]), 4)}
    info = {"mode": "vanished", "tau": tau, "expect": expect, "classes": per}
    if np.all(w == 1.0):
        info["why"] = "no class vanished"
        return None, info
    info["factors"] = [round(float(v), 4) for v in w]
    return w, info


def view_heads(state, fit, weight, val, op, context):
    """fn(state, fit, weight, val, op, context) -> (state, record); see the module docstring.

    Op pair_new (default off): besides the pair the validation rows' confusions pick, the pair the parent gets wrong
    most often on the latest stage's new rows (training and validation rows of that stage, which the parent has not
    trained on) is tried as well: the selection runs again with that pair forced (``pair_force``), and the setting
    with the higher value over the measured sheets is kept (settings inside the old-row limit first). Rounds that
    keep the parent's setting are left as they are (ws_rsi11_a.md section 3)."""
    if not op.get("pair_new") or op.get("pair_force"):
        return _view_heads(state, fit, weight, val, op, context)
    base_op = {k: v for k, v in op.items() if k != "pair_new"}
    first = _view_heads(state, fit, weight, val, base_op, context)
    record = first[1]
    parent = (context or {}).get("parent")
    if parent is None or record.get("value") is None or str(record.get("selected_by", "")).startswith("parent's setting"):
        return first
    from . import forward
    n = len(state.meta.get("classes") or [])
    y = np.asarray(fit.y, np.int64)
    gf = _stages(fit, len(y))
    yv = np.asarray(val.y, np.int64)
    gv = _stages(val, len(yv))
    stage = int(max(gf.max(initial=0), gv.max(initial=0)))
    if stage < 1:
        return first
    x_new = np.concatenate([np.asarray(fit.x, np.float64)[gf == stage], np.asarray(val.x, np.float64)[gv == stage]])
    y_new = np.concatenate([y[gf == stage], yv[gv == stage]])
    if not len(y_new):
        return first
    confused = [(ab, c) for ab, c in _pairs_by_confusion(y_new, forward.predict(parent, x_new).argmax(1), n)
                if min(np.sum(y == ab[0]), np.sum(y == ab[1])) >= MIN_PAIR_ROWS]
    tried = tuple(record.get("pair_tried") or ())
    info = {"new_rows": int(len(y_new)), "pair": None, "confusions": 0}
    if not confused or tuple(confused[0][0]) == tried:
        info["why"] = "no new-row pair" if not confused else "same pair as the validation rows pick"
        if confused:
            info.update(pair=[int(c) for c in confused[0][0]], confusions=int(confused[0][1]))
        record["pair_new"] = info
        return first
    alt = [int(c) for c in confused[0][0]]
    info.update(pair=alt, confusions=int(confused[0][1]))
    second = _view_heads(state, fit, weight, val, dict(base_op, pair_force=alt), context)

    def key(rec):
        # A pass that stored no heads (zero coefficients, parameter limit) returns the stripped state: it always loses.
        value = rec.get("value")
        return (bool(rec.get("applied")), bool(rec.get("inside_old", True)),
                float("-inf") if value is None else float(value))
    info.update(value_first=record.get("value"), value_new=second[1].get("value"),
                pair_first=list(tried) or None)
    chosen = second if key(second[1]) > key(record) else first
    info["chosen"] = "new-row pair" if chosen is second else "validation pair"
    chosen[1]["pair_new"] = info
    return chosen


def _view_heads(state, fit, weight, val, op, context):
    """The selection and fit of ``view_heads`` for one pair choice (``pair_force`` fixes the pair)."""
    from . import forward
    from .checkpoint import finalize_extension_spec, validate_state
    from .weights import _empty_extension

    t0 = time.process_time()
    record = {"post": "view_heads", "applied": False}
    meta = state.meta
    classes = list(meta.get("classes") or [])
    n = len(classes)
    parent = context.get("parent") if context else None
    prev = None
    if parent is not None and parent.extension is not None:
        prev = parent.extension["spec"].get("view") or None
    x, y = np.asarray(fit.x, np.float64), np.asarray(fit.y, np.int64)
    present = np.unique(y)
    if meta["task"] != "classification" or n < 2:
        record["why"] = "classification only"
        return state, record
    keep = bool(op.get("keep", False))
    if keep and not prev:
        record["why"] = "keep: the parent has no heads to refit"
        return state, record
    if len(y) < MIN_FIT_ROWS or len(present) < 2:
        record["why"] = f"{len(y)} training rows in {len(present)} classes; heads kept as they were"
        return state, record
    w = None if (weight is None or op.get("row_weights") is False) else np.asarray(weight, np.float64)
    if w is not None and (len(w) != len(y) or np.all(w == w[0])):
        w = None
    if op.get("head_new_weight"):
        # Op head_new_weight (threshold refresh_weight): the heads weigh the latest stage's training rows by this
        # multiple, whatever weights the plan trained the network with (ws_rsi11_a.md section 2).
        g_fit = _stages(fit, len(y))
        latest = int(g_fit.max(initial=0))
        if latest >= 1 and np.any(g_fit == latest) and np.any(g_fit != latest):
            w = np.where(g_fit == latest, float(op["head_new_weight"]), 1.0)
            w = w / w.mean()
            record["head_weight"] = {"stage": latest, "multiple": float(op["head_new_weight"]),
                                     "rows": int(np.sum(g_fit == latest))}
    base = _strip(state)
    notes = []
    L = detect_blocks(x)
    pair_views = [tuple(v) if isinstance(v, (list, tuple)) else (v,) for v in _grid(op, "pair_views", PAIR_VIEWS)]
    full_views = list(_grid(op, "full_views", FULL_VIEWS))
    if L is None:
        L = 1
        pair_views, full_views = [("slog",)], ["slog"]
        notes.append("no block structure: per-column slog views only")
    shrinks = [float(v) for v in _grid(op, "shrinks", SHRINKS)]
    pair_shrinks = [float(v) for v in _grid(op, "pair_shrinks", shrinks)]
    c_grid = sorted({0.0, *(float(v) for v in _grid(op, "c_full", C_FULL))})
    s_grid = sorted({0.0, *(float(v) for v in _grid(op, "shares", SHARES))})
    if len(present) < n:
        notes.append(f"classes without training rows: {[classes[c] for c in range(n) if c not in present]}")
    have_val = val is not None and len(val.y) > 0
    xv = np.asarray(val.x, np.float64) if have_val else None
    yv = np.asarray(val.y, np.int64) if have_val else None
    p_val = forward.predict(base, xv) if have_val else None
    gf = _stages(fit, len(y))
    gv = _stages(val, len(yv)) if have_val else np.zeros(0, dtype=np.int64)
    stage = int(max(gf.max(initial=0), gv.max(initial=0)))

    def enough(pair):
        return pair is not None and min(np.sum(y == pair[0]), np.sum(y == pair[1])) >= MIN_PAIR_ROWS

    def setting_of(spec):
        pair = tuple(int(c) for c in spec["pair"]) if spec.get("pair") else None
        return (pair, tuple(spec["pair_views"]), spec["full_view"], float(spec["shrink"]),
                float(spec.get("pair_shrink", spec["shrink"])), float(spec["c_full"]), float(spec["share"]) if pair else 0.0)

    # candidate settings
    kept = keep or (bool(prev) and int(prev.get("stage", -1)) == stage and not op.get("reselect", False))
    if not have_val and not prev:
        record["why"] = "no validation rows and no earlier choice"
        return base, record
    if kept or not have_val:
        # Between arrivals the setting stays as the parent has it: rows of a new stage are what a choice is
        # measured on, and the same rows do not measure it twice.
        pair, pv, fv, sh, shp, cf, share = setting_of(prev)
        if not enough(pair):
            pair, share = None, 0.0
        grid, c_grid, s_grid = [(pv, fv, sh, shp)], [cf], [share]
        notes.append("keep: the parent's setting refitted on the training rows" if keep
                     else "same stage as the parent: its setting refitted on the training rows" if have_val
                     else "no validation rows: parent's choice refitted on the training rows")
    else:
        pair = None
        confused = [(ab, count) for ab, count in _pairs_by_confusion(yv, p_val.argmax(1), n) if enough(ab)]
        if confused:
            pair, record["pair_confusions"] = confused[0]
            earlier = tuple(int(c) for c in prev["pair"]) if (prev and prev.get("pair")) else None
            stays = [count for ab, count in confused if ab == earlier and count >= PAIR_KEEP * confused[0][1]]
            if stays:        # a pair is not dropped for one that is confused about as often
                pair, record["pair_confusions"] = earlier, stays[0]
        if op.get("pair_force") and enough(tuple(int(c) for c in op["pair_force"])):
            forced = tuple(int(c) for c in op["pair_force"])
            pair, record["pair_confusions"] = forced, next((c for ab, c in confused if ab == forced), 0)
            notes.append("pair forced (pair_new: the pair the parent gets wrong most on the new rows)")
        if pair is None:
            s_grid = [0.0]
            notes.append("no confused pair with enough training rows: full head only")
        if pair is None:
            pair_views, pair_shrinks = pair_views[:1], shrinks[:1]
        grid = list(itertools.product(pair_views, full_views, shrinks, pair_shrinks))
    fx = view_fixed(x, L)
    views_tr, views_va = {}, {}
    xh = x               # rows the heads are fitted on (op absent_shift moves those of absent classes)
    if op.get("absent_shift"):
        floor_c = np.tile(np.asarray(fx["floor"], np.float64), x.shape[1] // L)
        xh, moved = _absent_rows(x, y, gf, xv, yv, gv, n, floor_c, float(op["absent_shift"]),
                                 int(_grid(op, "absent_gap", ABSENT_GAP)))
        if moved:
            record["absent_shift"] = {classes[c]: v for c, v in moved.items()}
    prior = None
    power = float(op.get("prior_power") or 0.0)
    if stage == 0 and op.get("prior_power_first") is not None:
        # The first stage's recent rows are the validation objects without a training row (a whole batch on the
        # platform), later ones the few rows of the latest stage: the first may carry its own power.
        power = float(op["prior_power_first"])
    vanished = op.get("prior_classes") == "vanished"
    if power or vanished:
        probe_rows = np.zeros(0, dtype=np.intp)
        if have_val and stage == 0:
            from .postops import _object_index
            every = (context or {}).get("train")
            groups, _ = _object_index(val, fit if every is None else every)
            probe_rows = np.concatenate(groups) if groups else probe_rows
        if vanished:
            parent_w = None
            if prev and prev.get("prior") and parent.extension["fixed"].get("view_prior") is not None:
                parent_w = np.asarray(parent.extension["fixed"]["view_prior"], np.float64)
                parent_w = parent_w if len(parent_w) == n else None
            prior, record["prior"] = _vanished_prior(
                y, gf, yv, gv, n, stage, probe_rows, float(_grid(op, "prior_alpha", PRIOR_ALPHA)),
                float(_grid(op, "prior_ratio", PRIOR_RATIO)), float(_grid(op, "prior_expect", PRIOR_EXPECT)),
                float(_grid(op, "prior_floor", PRIOR_FLOOR)), parent_w,
                (power or 1.0) if op.get("prior_soft") else None, bool(op.get("prior_vanish_later", False)))
            record["prior"]["classes"] = {classes[c]: v for c, v in record["prior"]["classes"].items()}
        else:
            prior, record["prior"] = _class_prior(y, gf, yv, gv, n, stage, probe_rows, power,
                                                  float(_grid(op, "prior_alpha", PRIOR_ALPHA)),
                                                  str(_grid(op, "prior_classes", "all")),
                                                  int(_grid(op, "prior_min_rows", PRIOR_MIN_ROWS)))

    def view(name, rows, cache, data):
        if name not in cache:
            cache[name] = make_view(data, name, fx)
        return cache[name][rows] if rows is not None else cache[name]

    pm = None if pair is None else (y == pair[0]) | (y == pair[1])
    full_heads, pair_heads = {}, {}

    def fit_full(fv, sh, rows=None):
        z = view(fv, rows, views_tr, xh)
        return fit_lda(z, y if rows is None else y[rows], n, sh, None if w is None else (w if rows is None else w[rows]))

    def fit_pair(v, sh, rows=None):
        rows = pm if rows is None else rows & pm
        return fit_lda(view(v, rows, views_tr, xh), (y[rows] == pair[1]).astype(int), 2, sh, None if w is None else w[rows])

    def main_full(fv, sh):
        if (fv, sh) not in full_heads:
            full_heads[fv, sh] = fit_full(fv, sh)
        return full_heads[fv, sh]

    def main_pair(pv, sh):
        if (pv, sh) not in pair_heads:
            pair_heads[pv, sh] = [fit_pair(v, sh) for v in pv]
        return pair_heads[pv, sh]

    # What a setting is measured on. "clean": the validation rows as they are. When a choice is open, three more:
    # "trend" continues the measured shift between older and newer rows, "gain" gives every block its own gain,
    # "forward" replays each later stage (heads from the rows before it, the parent's network, its validation rows).
    # The next objects a model meets have drifted further, so a setting has to hold on all of them.
    sheets = []          # {"kind", "y", "mix": fn(fv, sh, cf) -> (classes, gate rows), "odds": fn(pv, sh) -> pair probability}
    stress = {}

    def sheet(kind, data, p, labels, cache, rows=None, heads=None):
        soft, mixes, odds = {}, {}, {}

        def mix(fv, sh, cf):
            key = (fv, sh, cf) if cf else None
            if key not in mixes:
                out = p
                if cf:
                    if (fv, sh) not in soft:
                        h = main_full(fv, sh) if heads is None else heads["full"](fv, sh)
                        soft[fv, sh] = _softmax(lda_scores(view(fv, rows, cache, data), h))
                    out = (1 - cf) * p + cf * soft[fv, sh]
                top = out.argmax(1)
                mixes[key] = (top, None if pair is None else _gate_rows(out, top, pair),
                              None if prior is None else (out * prior).argmax(1))
            return mixes[key]

        def pair_q(pv, sh):
            if (pv, sh) not in odds:
                hs = main_pair(pv, sh) if heads is None else heads["pair"](pv, sh)
                odds[pv, sh] = None if hs is None else _sigmoid(np.mean(
                    [lda_scores(view(v, rows, cache, data), h) @ np.array([-1.0, 1.0]) for v, h in zip(pv, hs)], axis=0))
            return odds[pv, sh]

        sheets.append({"kind": kind, "y": labels, "mix": mix, "odds": pair_q})

    if have_val:
        sheet("clean", xv, p_val, yv, views_va)
    if have_val and not kept:
        floor = np.tile(np.asarray(fx["floor"], np.float64), x.shape[1] // L)
        # trend: older rows -> newer rows at the latest stage cut with enough rows; without arrivals the training
        # rows -> the validation rows (validation objects that never enter training show the shift there)
        # The shift is taken per stage: the older rows lie `gap` stages behind the newer ones on average, and a
        # step of 1.0 continues the drift by one stage, whatever the length of the history.
        delta, cut, used, gap = None, 0, 0, 1.0
        for cut in range(stage, 0, -1):
            newer_f, newer_v = gf >= cut, gv >= cut
            delta, used = _log_shift(x[~newer_f], y[~newer_f], np.concatenate([x[newer_f], xv[newer_v]]),
                                     np.concatenate([y[newer_f], yv[newer_v]]), n, floor)
            if delta is not None:
                gap = max(1.0, float(np.concatenate([gf[newer_f], gv[newer_v]]).mean() - gf[~newer_f].mean()))
                break
        if delta is None:
            cut = 0
            delta, used = _log_shift(x, y, xv, yv, n, floor)
        steps = [float(v) for v in _grid(op, "trend_steps", TREND_STEPS)] if delta is not None else []
        for step in steps:
            xk = xv * np.exp(step / gap * delta)
            sheet("trend", xk, forward.predict(base, xk), yv, {})
        if steps:
            stress["trend"] = {"steps": steps, "classes": used, "cut": cut, "stage_gap": round(gap, 3),
                               "shift_sd": round(float(np.std(delta)) / gap, 4)}
        sigma = float(_grid(op, "gain_sigma", GAIN_SIGMA))
        draws = int(_grid(op, "gain_draws", GAIN_DRAWS)) if (L > 1 and sigma > 0) else 0
        rng = np.random.default_rng(np.random.SeedSequence([20261128, int(L), int(x.shape[1]), max(draws, 1)]))
        for _ in range(draws):
            xk = xv * np.repeat(np.exp(rng.normal(0.0, sigma, size=x.shape[1] // L)), L)
            sheet("gain", xk, forward.predict(base, xk), yv, {})
        if draws:
            stress["gain"] = {"sigma": sigma, "draws": draws}
        scope = op.get("forward", True)
        if stage >= 1 and scope:
            p_before = forward.predict(_strip(parent), xv) if parent is not None else p_val
            # "unseen": only stages whose training rows are all flagged new (rsi.strategy.arrivals: the rows of the
            # current stage), which the parent's network has not trained on at the stage's arrival round; with every
            # stage the parent's network already knows the replayed rows' drift (handoff ws_rsi9_heads.md).
            fresh = np.asarray(fit.new, bool) if scope == "unseen" else None
            origins = []
            for g in sorted(set(gv[gv >= 1].tolist())):
                before, rows_v = gf < g, np.flatnonzero(gv == g)
                if int(before.sum()) < MIN_FIT_ROWS or len(np.unique(y[before])) < 2:
                    continue
                if fresh is not None and not (np.any(gf == g) and fresh[gf == g].all()):
                    continue
                pair_ok = pair is not None and min(np.sum(y[before] == pair[0]), np.sum(y[before] == pair[1])) >= MIN_PAIR_ROWS
                memo = {}

                def full_at(fv, sh, before=before, memo=memo):
                    if ("f", fv, sh) not in memo:
                        memo["f", fv, sh] = fit_full(fv, sh, before)
                    return memo["f", fv, sh]

                def pair_at(pv, sh, before=before, memo=memo, pair_ok=pair_ok):
                    if not pair_ok:
                        return None
                    if ("p", pv, sh) not in memo:
                        memo["p", pv, sh] = [fit_pair(v, sh, before) for v in pv]
                    return memo["p", pv, sh]

                sheet("forward", xv, p_before[rows_v], yv[rows_v], views_va, rows=rows_v,
                      heads={"full": full_at, "pair": pair_at})
                origins.append(int(g))
            n_forward = int(sum(len(s["y"]) for s in sheets if s["kind"] == "forward"))
            if n_forward < FORWARD_MIN_ROWS:
                sheets[:] = [s for s in sheets if s["kind"] != "forward"]
            elif origins:
                stress["forward"] = {"stages": origins, "rows": n_forward, **({"scope": "unseen"} if fresh is not None else {})}

    # Rows of earlier stages: a setting that brings more errors there than the decision table lets a candidate
    # have against its parent would be trained for nothing, so such settings only count when no other is left.
    old_rows, allowed_old, parent_old = np.zeros(0, dtype=np.intp), None, None
    if have_val and not kept and stage >= 1 and parent is not None:
        old_rows = np.flatnonzero(gv < stage)
        if len(old_rows):
            parent_old = int((forward.predict(parent, xv[old_rows]).argmax(1) != yv[old_rows]).sum())
            allowed_old = float(_grid(op, "old_cap", OLD_CAP)) * parent_old

    def measure(pv, fv, sh, shp, cf, share):
        """(value, parts, errors on old rows): parts are the macro F1 per kind (forward: over the rows of all
        replayed stages)."""
        parts, pooled_y, pooled_hat, old = {}, [], [], 0
        for s in sheets:
            hat, gate, base_hat = s["mix"](fv, sh, cf)
            q = s["odds"](pv, shp) if (share and pair is not None) else None
            if q is not None:
                hat = _pair_hat(hat, *gate, pair, q, share, prior, base_hat)
            elif prior is not None:
                hat = base_hat
            if s["kind"] == "clean" and len(old_rows):
                old = int((hat[old_rows] != yv[old_rows]).sum())
            if s["kind"] == "forward":
                pooled_y.append(s["y"])
                pooled_hat.append(hat)
            else:
                parts.setdefault(s["kind"], []).append(_macro_f1(s["y"], hat, n))
        parts = {k: float(np.mean(v)) for k, v in parts.items()}
        if pooled_y:
            parts["forward"] = _macro_f1(np.concatenate(pooled_y), np.concatenate(pooled_hat), n)
        return float(np.mean(list(parts.values()))), parts, old

    best = clean_best = held = None
    families = {}        # best value per pair-view option and per full view, for the record
    over, old_errors = 0, None
    for pv, fv, sh, shp in grid:
        if not have_val:
            best = (None, pv, fv, sh, shp, c_grid[0], s_grid[0], None, {})
            break
        for cf in c_grid:
            for share in s_grid:
                value, parts, old = measure(pv, fv, sh, shp, cf, share)
                same = bool(prev) and setting_of(prev) == (pair if share else None, tuple(pv), fv, sh, shp, cf, share)
                inside = allowed_old is None or old <= allowed_old + 1e-9
                over += not inside
                key = (inside, round(value, 6), same, -cf - share, -sh - shp)
                if best is None or key > best[0]:
                    best = (key, pv, fv, sh, shp, cf, share, value, parts)
                    old_errors = old
                if same and inside:
                    held = ((key, pv, fv, sh, shp, cf, share, value, parts), old)
                ckey = (round(parts["clean"], 6), same, -cf - share, -sh - shp)
                if clean_best is None or ckey > clean_best[0]:
                    clean_best = (ckey, pv, fv, sh, shp, cf, share, value, parts)
                names = (["pair " + "+".join(pv)] if share else []) + (["full " + fv] if cf else [])
                for name in names or ["network"]:
                    if name not in families or value > families[name][0]:
                        families[name] = (value, parts)
    switch_margin = float(_grid(op, "switch_margin", SWITCH_MARGIN))
    if held is not None and best[1:7] != held[0][1:7] and best[7] < held[0][7] + switch_margin:
        # The parent's setting stays unless another one is clearly ahead: a change of setting on a small
        # difference is a change of model that the rows at hand do not back.
        record["switch"] = {"best_value": round(best[7], 4), "parent_setting_value": round(held[0][7], 4), "kept": True}
        best, old_errors = held
    _, pv, fv, sh, shp, cf, share, value, parts = best
    if have_val:
        record.update(value=round(float(value), 6) if value is not None else None,
                      inside_old=bool(best[0][0]) if best[0] is not None else True,
                      pair_tried=[int(pair[0]), int(pair[1])] if pair is not None else None)
        record.update(network_val_f1=round(_macro_f1(yv, p_val.argmax(1), n), 6), val_f1=round(parts["clean"], 6),
                      grid=len(grid) * len(c_grid) * len(s_grid),
                      selected_by=("parent's setting (keep)" if keep else "parent's setting") if kept
                      else "mean over " + ", ".join(sorted(parts)),
                      scores={k: round(v, 4) for k, v in parts.items()})
        if allowed_old is not None:
            record["old_rows"] = {"rows": int(len(old_rows)), "parent_errors": parent_old, "allowed": allowed_old,
                                  "errors": old_errors, "settings_over": int(over)}
        if stress:
            record["stress"] = stress
            record["families"] = {k: [round(v, 4)] + [round(q[m], 4) for m in sorted(q)] for k, (v, q) in sorted(families.items())}
        if not kept and clean_best[1:7] != best[1:7]:
            c = clean_best
            record["validation_alone"] = {"pair_views": list(c[1]), "full_view": c[2], "c_full": c[5], "share": c[6],
                                          "scores": {k: round(v, 4) for k, v in c[8].items()}}
    if not cf and not share and prior is None:
        record["why"] = "no head setting beats the network on the measured sheets"
        record["notes"] = notes
        record["cpu_seconds"] = round(time.process_time() - t0, 3)
        return base, record
    arrays = {"view_scale": fx["scale"], "view_floor": fx["floor"]}
    if prior is not None:
        arrays["view_prior"] = prior
    if cf:
        arrays.update({f"view_full_{k}": v for k, v in main_full(fv, sh).items()})
    if share:
        for j, h in enumerate(main_pair(pv, shp)):
            arrays.update({f"view_pair_{j}_{k}": v for k, v in h.items()})
    arrays = {k: np.atleast_1d(np.asarray(v, np.float64)) for k, v in arrays.items()}
    elements = int(sum(v.size for v in arrays.values()))
    total = int(meta["parameter_count"]) + _element_count(base.extension) + elements
    if total >= MAX_PARAMETERS:
        record["why"] = f"heads would bring the total to {total} elements (limit {MAX_PARAMETERS})"
        return base, record
    result = base
    if result.extension is None:
        result.extension = _empty_extension(meta)
    ext = result.extension
    ext["fixed"].update(arrays)
    ext["spec"]["view"] = {"L": int(L), "pair": [int(pair[0]), int(pair[1])] if (pair and share) else None,
                           "pair_views": list(pv), "full_view": fv, "shrink": float(sh), "pair_shrink": float(shp),
                           "c_full": float(cf), "share": float(share), "gate": True,
                           "stage": int(prev.get("stage", -1)) if keep else int(stage)}
    if prior is not None:
        ext["spec"]["view"]["prior"] = True
    finalize_extension_spec(ext)
    validate_state(result)
    record.update(applied=True, block_length=int(L), pair=[classes[i] for i in pair] if (pair and share) else None,
                  pair_views=list(pv), full_view=fv, shrink=sh, pair_shrink=shp, c_full=cf, share=share,
                  elements=elements, notes=notes, cpu_seconds=round(time.process_time() - t0, 3))
    return result, record


from .postops import register  # noqa: E402

register("view_heads", view_heads, _check)
