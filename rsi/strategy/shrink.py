"""Shrinkage toward the parent under weak evidence (spec 5.3, execution rule).

A candidate that passed the decision table is interpolated with the parent at ratios such as
{0.25, 0.5, 0.75, 1.0}; the training-internal holdout picks the ratio (ties: the smaller one) and
the interpolated model is what gets submitted.

``rsi.core.weights.interpolate`` needs two states of the same structure. When the candidate added
structure the parent lacks (a residual branch, a calibration, widened trunk units), ``zero_anchor``
builds the parent in the candidate's structure with the added parts at their zero start: output
weights of new branch / new hidden units and calibration parameters are 0, so the anchor's output
equals the parent's exactly; input-side weights of the added parts are copied from the candidate
(they have no effect while the output weights are 0). Interpolating anchor -> candidate therefore
scales the added parts from their zero start.
"""
from __future__ import annotations

import numpy as np

from . import backend as B

ZERO_START = ("branch_w2", "branch_b2", "calib_offset", "calib_logslope")


def _pad(parent_value, cand_value, axis, fill_from_candidate):
    extra = cand_value.shape[axis] - parent_value.shape[axis]
    if extra <= 0:
        return parent_value.copy()
    tail = np.take(cand_value, range(parent_value.shape[axis], cand_value.shape[axis]), axis=axis)
    return np.concatenate([parent_value, tail if fill_from_candidate else np.zeros_like(tail)], axis=axis)


def zero_anchor(parent, cand):
    """The parent expressed in the candidate's structure (added parts at zero start)."""
    from rsi.core.checkpoint import clone_state
    anchor = clone_state(cand)
    axes = {"w1": 1, "b1": 0, "w2": 0, "b2": 0}
    for name, axis in axes.items():
        anchor.trunk[name] = _pad(parent.trunk[name], cand.trunk[name], axis, fill_from_candidate=name != "w2")
        for group, source in ((anchor.adam_first, parent.adam_first), (anchor.adam_second, parent.adam_second)):
            group[name] = _pad(source[name], cand.trunk[name] * 0, axis, fill_from_candidate=False)
    if anchor.extension is not None:
        old = parent.extension or {"params": {}, "adam_first": {}, "adam_second": {}}
        ext = anchor.extension
        for name, value in ext["params"].items():
            if name in old["params"] and np.shape(old["params"][name]) == np.shape(value):
                ext["params"][name] = np.array(old["params"][name], dtype=np.float64)
                ext["adam_first"][name] = np.array(old["adam_first"][name], dtype=np.float64)
                ext["adam_second"][name] = np.array(old["adam_second"][name], dtype=np.float64)
            else:
                if name in ZERO_START:
                    ext["params"][name] = np.zeros_like(value)
                ext["adam_first"][name] = np.zeros_like(value)
                ext["adam_second"][name] = np.zeros_like(value)
    return anchor


def interpolated(parent, cand, alpha: float):
    """(1 - alpha) * anchor + alpha * candidate with rsi.core.weights.interpolate."""
    from rsi.core.weights import interpolate
    return interpolate(zero_anchor(parent, cand), cand, float(alpha))


def anchor_matches(parent, cand, x, tol: float = 1e-9, heads: bool = True) -> bool:
    """Check that the anchor reproduces the parent's output on x (safety before shrinking).

    heads=False compares the networks without view heads (rsi.core.addon_view): a candidate whose heads were
    refitted (threshold refresh_heads) carries other head arrays than the parent, and the anchor takes the
    candidate's, so the interpolation scales the network and keeps the refitted heads."""
    anchor = zero_anchor(parent, cand)
    if not heads:
        from rsi.core.addon_view import _strip
        parent, anchor = _strip(parent), _strip(anchor)
    a = B.predict(parent, x)
    b = B.predict(anchor, x)
    return a is not None and b is not None and np.allclose(a, b, rtol=0, atol=tol * max(1.0, float(np.max(np.abs(a)))))


def shrink_candidate(entry: dict, parent_entry: dict, parent, val, task, th: dict) -> dict:
    """Pick the ratio on the holdout and build the submitted interpolation.

    Returns {"ok", "alpha", "alphas": {ratio: holdout error}, "holdout_rows", "new_validation_rows",
    "new_error", "holdout_error", "state", "why"}.
    """
    alphas = sorted(float(a) for a in th.get("shrink_alphas", [0.25, 0.5, 0.75, 1.0]))
    hold = parent_entry.get("hold_data")
    sub = entry.get("holdout_trained")
    out = {"ok": False, "alpha": 1.0, "alphas": {}, "holdout_rows": 0 if hold is None else len(hold.ids),
           "new_validation_rows": int(np.sum(val.new)), "state": None}
    if hold is None or sub is None or entry.get("trained") is None:
        out["why"] = "no training holdout for this candidate"
        return out
    full = entry["trained"].state
    try:
        heads = not th.get("refresh_heads", False)
        if not (anchor_matches(parent, sub.state, hold.x, heads=heads) and anchor_matches(parent, full, val.x, heads=heads)):
            out["why"] = "zero anchor does not reproduce the parent output"
            return out
        for alpha in alphas:
            err = B.error_of(B.evaluate(interpolated(parent, sub.state, alpha), hold, task), task)
            out["alphas"][f"{alpha:g}"] = None if err is None else round(float(err), 6)
        scored = [(err, alpha) for alpha in alphas if (err := out["alphas"][f"{alpha:g}"]) is not None]
        best = min(e for e, _ in scored)
        chosen = min(a for e, a in scored if e <= best + 1e-12)  # ties: the smaller ratio
        state = full if chosen == 1.0 else interpolated(parent, full, chosen)
    except Exception as exc:
        out["why"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    new = np.asarray(val.new, bool)
    out.update(ok=True, alpha=chosen, state=state, holdout_error=out["alphas"][f"{chosen:g}"],
               new_error=B.error_of(B.evaluate(state, val, task, new), task) if new.any() else None,
               why="ratio picked on the training holdout")
    return out
