"""Program check-up (spec section 3): a few-second scan of the current data and parent model.

Everything is derived from the data and the task contract: column positions found here are
measurements of this dataset, never constants. Fit-type statistics use training rows; the
validation rows are only measured.
"""
from __future__ import annotations

import time

import numpy as np

from . import backend as B

FLAGS = ("skewed_features", "confusion_pair", "regime_columns", "new_device", "capacity_limited",
         "monotone_residual", "low_new_share", "class_imbalance", "temporal_drift", "one_sided_error",
         "weak_gains")


def evidence_level(n_new_val: int, th: dict) -> str:
    if n_new_val >= th["evidence_strong"]:
        return "strong"
    if n_new_val >= th["evidence_medium"]:
        return "medium"
    return "weak"


def _skewness(x):
    centered = x - x.mean(axis=0)
    std = centered.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = (centered ** 3).mean(axis=0) / np.where(std > 1e-12, std ** 3, np.inf)
    return np.nan_to_num(skew)


def skew_scan(x) -> dict:
    """Per-column skewness and magnitude span (log10 of p99/p50 of |x|)."""
    if len(x) < 3:
        return {"skewed": [], "share": 0.0, "max_span": 0.0}
    a = np.abs(x)
    p50, p99 = np.percentile(a, 50, axis=0), np.percentile(a, 99, axis=0)
    span = np.log10((p99 + 1e-12) / (p50 + 1e-12))
    skew = _skewness(x)
    skewed = np.flatnonzero((np.abs(skew) > 2.0) & (span > 1.0))
    order = skewed[np.argsort(-np.abs(skew[skewed]))]
    return {"skewed": [int(i) for i in order[:5]], "count": int(len(skewed)), "share": round(len(skewed) / x.shape[1], 3),
            "max_span": round(float(np.max(span)), 2)}


def shift_scan(x_ref, x_new) -> dict:
    """Standardized mean difference of x_new against x_ref per column."""
    if len(x_ref) < 2 or len(x_new) < 1:
        return {"max": 0.0, "mean": 0.0, "share_over_1": 0.0, "top": []}
    std = x_ref.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    smd = np.abs(x_new.mean(axis=0) - x_ref.mean(axis=0)) / std
    top = np.argsort(-smd)[:3]
    return {"max": round(float(smd.max()), 3), "mean": round(float(smd.mean()), 3),
            "share_over_1": round(float((smd > 1).mean()), 3), "top": [int(i) for i in top]}


def novelty_scan(x_old, x_new, x_ref_old=None) -> dict:
    """How far the new rows sit from the old training rows.

    Each row's distance is the RMS of its standardized values (old training mean and std, clipped at
    10). ``ratio`` = median distance of the new rows / median distance of old reference rows
    (old validation rows when given, else the old training rows themselves).
    """
    if len(x_old) < 2 or len(x_new) < 1:
        return {"ratio": None, "new_median": None, "old_median": None}
    mean, std = x_old.mean(axis=0), x_old.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)

    def dist(x):
        return np.sqrt(np.mean(np.clip((x - mean) / std, -10, 10) ** 2, axis=1))
    ref = x_ref_old if x_ref_old is not None and len(x_ref_old) else x_old
    d_new, d_old = float(np.median(dist(x_new))), float(np.median(dist(ref)))
    return {"ratio": round(d_new / max(d_old, 1e-12), 3), "new_median": round(d_new, 3), "old_median": round(d_old, 3)}


def regime_scan(x, max_levels: int = 10, min_share: float = 0.01, rule: str = "legacy") -> dict:
    """Columns whose training values fall into a few well separated levels (operating conditions).

    rule "unified" (threshold regime_rule): the shared rule rsi.core.weights.unified_regimes, the same one the
    regime_branch tool uses (its own level limit of 8); the result also carries the regime count and shares."""
    if rule == "unified":
        from rsi.core.weights import unified_regimes
        found = unified_regimes(np.asarray(x, dtype=float))
        return {"columns": found["columns"], "levels": {str(k): v for k, v in found["levels"].items()},
                "rule": "unified", "n_regimes": found["n_regimes"], "shares": [round(v, 4) for v in found["shares"]]}
    found = {}
    if len(x) < 20:
        return {"columns": [], "levels": {}}
    for j in range(x.shape[1]):
        col = x[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi - lo < 1e-12:
            continue
        bins = np.floor((col - lo) / (hi - lo) * 49.999).astype(int)
        counts = np.bincount(bins, minlength=50)
        occupied = counts > 0
        # Contiguous occupied bins form one level.
        levels, run = [], 0
        for c, o in zip(counts, occupied):
            if o:
                run += c
            elif run:
                levels.append(run)
                run = 0
        if run:
            levels.append(run)
        levels = np.asarray(levels)
        big = levels[levels >= min_share * len(col)]
        if 2 <= len(big) <= max_levels and big.sum() >= 0.99 * len(col) and occupied.sum() <= 25:
            found[j] = int(len(big))
    return {"columns": sorted(found), "levels": {str(k): v for k, v in found.items()}}


def _spearman(a, b) -> float:
    if len(a) < 5:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _predicted(result):
    if not result:
        return None
    for key in ("pred", "prediction", "predictions", "predicted"):
        if result.get(key) is not None:
            return np.asarray(result[key])
    return None


def confusion_scan(result, data, task, predicted=None) -> dict | None:
    k = len(task.classes)
    matrix = None
    if result and result.get("confusion") is not None:
        matrix = np.asarray(result["confusion"], dtype=float)
    else:
        pred = _predicted(result) if predicted is None else np.asarray(predicted)
        if pred is not None:
            if pred.ndim == 2:
                pred = pred.argmax(axis=1)
            matrix = np.zeros((k, k))
            np.add.at(matrix, (np.asarray(data.y, dtype=int), pred.astype(int)), 1)
    if matrix is None or matrix.shape != (k, k):
        return None
    off = matrix.copy()
    np.fill_diagonal(off, 0)
    errors = float(off.sum())
    if errors == 0:
        return {"pair": None, "share": 0.0, "errors": 0}
    sym = off + off.T
    i, j = np.unravel_index(np.argmax(np.triu(sym, 1)), sym.shape)
    return {"pair": [task.classes[i], task.classes[j]], "count": int(sym[i, j]), "errors": int(errors),
            "share": round(float(sym[i, j] / errors), 3)}


NEW_ROWS_MIN = 5  # new validation rows needed before the new-row-only scans run


def _segments(rows, y, cuts) -> dict:
    seg = np.digitize(y, cuts)
    return {name: (round(float(np.sqrt(np.mean(rows[seg == i] ** 2))), 4) if (seg == i).any() else None)
            for i, name in enumerate(("low", "mid", "high"))}


def _residual(result, y) -> dict | None:
    signed = None if not result else result.get("signed_error")
    pred = _predicted(result)
    if signed is None and pred is not None and len(pred) == len(y):
        signed = pred.reshape(-1) - y
    if signed is None or len(signed) != len(y) or not len(y):
        return None
    resid = np.asarray(signed, dtype=float)
    bias = float(resid.mean() / max(np.sqrt(np.mean(resid ** 2)), 1e-12))
    return {"spearman_vs_target": round(_spearman(resid, y), 3), "bias_share": round(bias, 3)}


def new_row_scan(parent, val, task, new_va, probs=None, cuts=None) -> dict | None:
    """Check-up of the new validation rows alone (at least NEW_ROWS_MIN): classification the most confused class
    pair; regression the residual correlation and bias and the errors per target segment (all-row cut points)."""
    if int(new_va.sum()) < NEW_ROWS_MIN:
        return None
    result = B.evaluate(parent, val, task, new_va)
    out = {"rows": int(new_va.sum())}
    if task.kind == "classification":
        sub = B.subset(val, new_va)
        pred = None if probs is None else np.asarray(probs)[new_va]
        out["confusion"] = confusion_scan(result, sub, task, pred)
        return out
    y = np.asarray(val.y, dtype=float)[new_va]
    rows = B.per_row(result)
    if rows is not None and len(rows) == len(y) and cuts is not None:
        out["life_segments"] = _segments(rows, y, cuts)
    residual = _residual(result, y)
    if residual is not None:
        out["residual"] = residual
    return out


def _err(model, data, task, mask=None):
    return B.error_of(B.evaluate(model, data, task, mask), task)


def diagnose(parent, train, val, task, history: list[dict], notebook, *, thresholds=None,
             budget_s=None, arrivals: dict | None = None, predict_fn=None) -> dict:
    """Check-up report: sample counts, evidence, drift tier, feature scans, parent errors and flags."""
    th = thresholds or B.thresholds()
    started = time.perf_counter()
    new_tr, new_va = np.asarray(train.new, bool), np.asarray(val.new, bool)
    n_new_val = int(new_va.sum())
    report = {
        "task": task.kind, "metric": task.metric, "higher_is_better": task.higher_is_better,
        "stage": int(np.max(train.group)) if len(train.group) else 0,
        "rows": {"train": len(train.ids), "validation": len(val.ids), "new_train": int(new_tr.sum()),
                 "new_validation": n_new_val},
        "new_train_share": round(float(new_tr.mean()) if len(new_tr) else 0.0, 4),
        "evidence": evidence_level(n_new_val, th),
    }
    if arrivals:
        report["data_changed"] = bool(arrivals.get("changed"))
        report["stage"] = int(arrivals.get("stage", report["stage"]))
    x = np.asarray(train.x, dtype=float)
    report["skew"] = skew_scan(x)
    report["shift"] = shift_scan(x[~new_tr], x[new_tr]) if new_tr.any() and (~new_tr).any() else shift_scan(x, np.asarray(val.x))
    report["regime_rule"] = str(th.get("regime_rule", "legacy"))  # read by the regime_branch tool as well
    report["regimes"] = regime_scan(x, rule=report["regime_rule"])
    xv = np.asarray(val.x, dtype=float)
    new_rows = np.concatenate([x[new_tr], xv[new_va]]) if (new_tr.any() or new_va.any()) else x[:0]
    report["novelty"] = novelty_scan(x[~new_tr], new_rows, xv[~new_va])

    # Target side.
    y = np.asarray(train.y)
    if task.kind == "classification":
        k = len(task.classes)
        old_p = np.bincount(y[~new_tr].astype(int), minlength=k) / max(1, int((~new_tr).sum()))
        new_p = np.bincount(y[new_tr].astype(int), minlength=k) / max(1, int(new_tr.sum()))
        counts = np.bincount(y.astype(int), minlength=k)
        report["classes"] = {"share": [round(float(v), 3) for v in counts / max(1, counts.sum())],
                             "new_vs_old_l1": round(float(np.abs(new_p - old_p).sum()), 3) if new_tr.any() else 0.0,
                             "imbalance": round(float(counts.max() / max(1, counts[counts > 0].min())), 2)}
    else:
        def q(v):
            return [round(float(t), 3) for t in np.percentile(v, [25, 50, 75])] if len(v) else None

        def mean(v):
            return round(float(np.mean(v)), 3) if len(v) else None
        # Target quartiles [25, 50, 75] and means of old and new training rows (record only).
        report["target"] = {"old": q(y[~new_tr]), "new": q(y[new_tr]), "old_mean": mean(y[~new_tr]),
                            "new_mean": mean(y[new_tr]), "std": round(float(y.std()), 4)}

    # Parent errors: capacity and new versus old rows.
    res_all = B.evaluate(parent, val, task)
    res_train = B.evaluate(parent, train, task)
    err_train, err_val = B.error_of(res_train, task), B.error_of(res_all, task)
    err_new, err_old = _err(parent, val, task, new_va), _err(parent, val, task, ~new_va)
    report["parent"] = {"metric": B.metric_of(res_all), "train_error": err_train, "val_error": err_val,
                        "new_error": err_new, "old_error": err_old,
                        "gap": None if err_new is None or err_old is None else round(err_new - err_old, 6)}
    ratio = None
    if err_new is not None and err_old is not None:
        ratio = err_new / err_old if err_old > 1e-12 else (1.0 if err_new <= 1e-12 else float("inf"))
    report["drift_ratio"] = None if ratio is None else round(ratio, 4)
    previous = [h.get("new_error_after") for h in history if h.get("stage", -1) < report["stage"]
                and B.finite(h.get("new_error_after"))]
    worse = bool(previous and err_new is not None and err_new > th["stage_worsen_ratio"] * previous[-1])
    novel = B.finite(report["novelty"].get("ratio")) and report["novelty"]["ratio"] >= th["novelty_ratio"]
    report["tier"] = "jump" if n_new_val > 0 and ((ratio is not None and ratio >= th["drift_ratio"]) or worse or novel) else "mild"
    report["stage_worse"] = worse

    flags = []
    if report["skew"]["count"] and report["skew"]["share"] >= 0.1:
        flags.append("skewed_features")
    if report["regimes"]["columns"]:
        flags.append("regime_columns")
    if novel:
        flags.append("new_device")
    if 0 < report["new_train_share"] < float(th.get("new_focus_max_share", 0.15)):
        # Same limit as the rule-added new-data candidates (new_focus_max_share).
        flags.append("low_new_share")
    if new_tr.any() and ratio is not None and ratio >= 1.2:
        flags.append("temporal_drift")
    if err_train is not None and err_val is not None and err_val > 0:
        level = err_train if task.kind == "classification" else err_train / max(float(y.std()), 1e-12)
        high = 0.05 if task.kind == "classification" else 0.3
        if err_train >= 0.8 * err_val and level > high:
            flags.append("capacity_limited")
    report["capacity"] = {"train_error": err_train, "val_error": err_val}
    if task.kind == "classification":
        try:
            probs = predict_fn(np.asarray(val.x)) if predict_fn is not None else B.predict(parent, np.asarray(val.x))
        except Exception:
            probs = None
        report["confusion"] = confusion_scan(res_all, val, task, probs)
        report["new_rows"] = new_row_scan(parent, val, task, new_va, probs)
        c = report["confusion"]
        if c and c.get("pair") and c["errors"] >= 3 and c["share"] >= 0.4:
            flags.append("confusion_pair")
        if report["classes"]["imbalance"] > 3:
            flags.append("class_imbalance")
    else:
        rows = B.per_row(res_all)
        yv = np.asarray(val.y, dtype=float)
        cuts = np.percentile(yv, [33.3, 66.7]) if len(yv) >= 3 else None
        if rows is not None and len(rows) == len(yv) and cuts is not None:
            report["life_segments"] = _segments(rows, yv, cuts)
        residual = _residual(res_all, yv)
        if residual is not None:
            report["residual"] = residual
            if abs(residual["spearman_vs_target"]) > 0.5:
                flags.append("monotone_residual")
            if abs(residual["bias_share"]) > 0.5:
                flags.append("one_sided_error")
        report["new_rows"] = new_row_scan(parent, val, task, new_va, cuts=cuts)
    experiments = [h for h in history if h.get("kind") == "experiment"]
    gains = [h.get("best_gain") for h in experiments[-2:]]
    if len(gains) == 2 and all(B.finite(g) and g < th["weak_gain"] for g in gains):
        flags.append("weak_gains")
    if th.get("forward_probe", False):
        # Objects behind the rows (threshold forward_probe): how uneven they are and how many validation objects
        # have no training row (the stand-in for the unseen objects the platform measures a stage's model on).
        from rsi.tools.analyzers import object_weights
        from .objects import probe
        _, info = object_weights(train.ids)
        found = probe(train, val)
        ratio_rows = info["largest"] / max(info["median"], 1.0) if info.get("structure") else 1.0
        report["objects"] = {"train": info["objects"] if info.get("structure") else None,
                             "largest_over_median": round(float(ratio_rows), 2),
                             "unseen_validation": len(found["objects"]), "status": found["status"]}
        if info.get("structure") and info["objects"] >= 3 and ratio_rows >= 5.0:
            flags.append("object_imbalance")
        if found["objects"]:
            flags.append("unseen_objects")
            # The parent is much worse on validation rows than on the rows it trained on: its outputs do not carry
            # over to unseen objects, the case the output_affine tool addresses.
            if err_train is not None and err_val is not None and err_val >= 1.5 * max(err_train, 1e-12):
                flags.append("unseen_gap")
    report["flags"] = flags
    report["new_tool_trigger"] = "weak_gains" in flags
    report["recent"] = [{k: h.get(k) for k in ("round", "stage", "tools", "selected", "best_gain") if k in h}
                        for h in history[-3:]]
    report["budget_s"] = None if budget_s is None else round(float(budget_s), 1)
    report["seconds"] = round(time.perf_counter() - started, 3)
    return report


def prompt_view(report: dict) -> dict:
    """The fields of the report that go into the model prompt (compact)."""
    p = report.get("parent", {})
    view = {"task": report["task"], "metric": report["metric"], "stage": report["stage"],
            "rows": report["rows"], "evidence": report["evidence"], "tier": report["tier"],
            "drift_ratio": report.get("drift_ratio"), "novelty": (report.get("novelty") or {}).get("ratio"),
            "flags": report["flags"],
            "parent": {k: (None if p.get(k) is None else round(p[k], 4)) for k in ("metric", "train_error", "new_error", "old_error")}}
    if report.get("confusion") and report["confusion"].get("pair"):
        view["confused"] = report["confusion"]["pair"]
    if report.get("residual"):
        view["residual"] = report["residual"]
    new = report.get("new_rows") or {}
    if new:
        compact = {"rows": new.get("rows")}
        if (new.get("confusion") or {}).get("pair"):
            compact["confused"] = new["confusion"]["pair"]
        if new.get("residual"):
            compact["residual"] = new["residual"]
        if new.get("life_segments"):
            compact["segments"] = new["life_segments"]
        if len(compact) > 1:
            view["new_rows"] = compact
    if report.get("objects"):
        view["objects"] = {k: report["objects"].get(k) for k in ("train", "largest_over_median", "unseen_validation")}
    if report.get("retry"):
        view["retry"] = report["retry"]
    if report.get("recent"):
        view["recent"] = report["recent"][-2:]
    return view
