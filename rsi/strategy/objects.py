"""Objects (devices, engines, batches) behind the rows, and the forward probe built from them.

The platform scores a model on objects it has not trained on yet: the artifact selected at the end of a stage is
measured on the objects that release data at the next stage (results/rsi/findings.md, section 23). The validation
rows of objects without any training row are the public stand-in for such objects, so a candidate's "forward"
value is measured there, object by object:

* ``object_keys``: the object a row belongs to, read from its id by dropping the trailing counter token
  (``xjtu_Bearing1_4_s000017`` -> ``xjtu_Bearing1_4``). Ids without such a token give one key per id, which
  ``probe`` reports as "no object structure".
* ``probe``: validation rows whose object has no training row, grouped by object.
* ``object_losses``: the primary metric per probe object in its loss form (RMSE, or 1 - macro F1).
* ``forward_ratio``: mean over probe objects of candidate loss / parent loss (parent = 1.0, lower is better),
  plus the worst single object. Every object counts the same, as every stage does on the platform.

Nothing here reads a target for fitting; validation rows are only measured.
"""
from __future__ import annotations

import re

import numpy as np

from . import backend as B

_TAIL = re.compile(r"^(?P<head>.+?)[_\-./:]+[A-Za-z]{0,3}\d+$")
MIN_ROWS = 5          # an object needs this many validation rows to be scored on its own


def object_key(identifier: str) -> str:
    """The id without its trailing counter token; the id itself when it has none."""
    match = _TAIL.match(str(identifier))
    return match.group("head") if match else str(identifier)


def object_keys(ids) -> np.ndarray:
    return np.array([object_key(i) for i in ids], dtype=object)


def probe(train, val, min_rows: int = MIN_ROWS) -> dict:
    """Validation objects without a training row.

    Returns {"mask": bool (n_val,), "keys": object array (n_val,), "objects": [key...], "rows": {key: n},
    "status": text}. ``objects`` is empty when ids carry no object structure (one key per row or a single key
    everywhere) or when every validation object also has training rows."""
    keys_val = object_keys(val.ids)
    keys_train = set(object_keys(train.ids).tolist())
    out = {"mask": np.zeros(len(val.ids), dtype=bool), "keys": keys_val, "objects": [], "rows": {}, "status": "ok"}
    distinct = sorted(set(keys_val.tolist()))
    if len(distinct) >= max(2, int(0.5 * len(keys_val))):
        out["status"] = "ids carry no object structure"
        return out
    counts = {k: int(np.sum(keys_val == k)) for k in distinct}
    unseen = [k for k in distinct if k not in keys_train and counts[k] >= min_rows]
    if not unseen:
        out["status"] = "every validation object has training rows"
        return out
    out["objects"] = unseen
    out["rows"] = {k: counts[k] for k in unseen}
    out["mask"] = np.isin(keys_val, unseen)
    return out


def object_losses(model, val, task, info: dict, result_all: dict | None = None) -> dict:
    """{object: loss} on the probe objects; loss is the primary metric in its lower-is-better form
    (regression: the metric; classification: 1 - metric)."""
    objects = info.get("objects") or []
    if not objects:
        return {}
    keys = info["keys"]
    losses = {}
    rows = None if result_all is None else result_all.get("per_row_error")
    for key in objects:
        mask = keys == key
        if task.kind == "regression" and task.metric == "rmse" and rows is not None and len(rows) == len(keys):
            losses[key] = float(np.sqrt(np.mean(np.square(np.asarray(rows)[mask]))))
            continue
        value = B.metric_of(B.evaluate(model, val, task, mask))
        if value is not None:
            losses[key] = 1.0 - value if task.higher_is_better else value
    return losses


def asymmetric_sum(error: np.ndarray, scale: float = 10.0) -> float:
    """Sum of an asymmetric exponential penalty: exp(e / scale) - 1 for an over-estimate e, exp(-e / (1.3 scale)) - 1
    for an under-estimate. scale 10 is the score the platform reports for remaining-life tasks (10 and 13 cycles).
    Exponents are capped to stay finite."""
    error = np.asarray(error, dtype=np.float64)
    scale = max(float(scale), 1e-12)
    return float(np.sum(np.where(error >= 0, np.expm1(np.minimum(error / scale, 700.0)),
                                 np.expm1(np.minimum(-error / (1.3 * scale), 700.0)))))


def exam_stats(signed_candidate, signed_parent, info: dict, *, exams: int = 200, share: float = 0.4,
               seed: int = 0, min_objects: int = 6, scale: float = 10.0) -> dict | None:
    """Simulated exams on the probe objects: how the candidate compares with the parent when a handful of unseen
    objects is drawn and part of their rows is scored, as the platform does for every stage.

    Each exam draws m = clip(objects / 7, 3, 40) probe objects with replacement and ``share`` of each one's rows.
    Returned: the median, lower quartile and lowest decile of ln(parent penalty sum / candidate penalty sum) (the
    asymmetric score, driven by the worst rows; above 0 = candidate better) and of 1 - RMSE(candidate) /
    RMSE(parent). None with fewer than ``min_objects`` probe objects or without per-row errors."""
    objects = info.get("objects") or []
    if signed_candidate is None or signed_parent is None or len(objects) < min_objects:
        return None
    c_all, p_all = np.asarray(signed_candidate, dtype=np.float64), np.asarray(signed_parent, dtype=np.float64)
    keys = info["keys"]
    if len(c_all) != len(keys) or len(p_all) != len(keys):
        return None
    rows = [np.flatnonzero(keys == k) for k in objects]
    m = int(min(40, max(3, round(len(objects) / 7))))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), len(objects), len(keys)]))
    logs, gains = [], []
    for _ in range(int(exams)):
        picked = rng.integers(0, len(objects), size=m)
        index = np.concatenate([rng.choice(rows[i], size=max(1, int(round(share * len(rows[i])))), replace=False)
                                for i in picked])
        c, p = c_all[index], p_all[index]
        logs.append(np.log(max(asymmetric_sum(p, scale), 1e-300) / max(asymmetric_sum(c, scale), 1e-300)))
        gains.append(1.0 - float(np.sqrt(np.mean(c ** 2))) / max(float(np.sqrt(np.mean(p ** 2))), 1e-12))
    q = lambda values, level: float(np.percentile(values, level))
    return {"exams": int(exams), "objects_per_exam": m, "scale": round(float(scale), 4),
            "penalty_log_median": q(logs, 50), "penalty_log_p25": q(logs, 25), "penalty_log_p10": q(logs, 10),
            "rmse_gain_median": q(gains, 50), "rmse_gain_p10": q(gains, 10)}


def forward_ratio(candidate: dict, parent: dict, task, rows: dict | None = None) -> dict | None:
    """Mean and worst candidate/parent loss ratio over the objects both sides measured; None without any.

    Each loss is floored (half a row for classification, a millionth of the parent's loss for regression) so an
    object the parent already gets right cannot blow the ratio up."""
    shared = [k for k in parent if k in candidate]
    if not shared:
        return None
    ratios = {}
    for key in shared:
        p, c = float(parent[key]), float(candidate[key])
        if task.kind == "classification":
            n = (rows or {}).get(key) or 0
            floor = 1.0 / (2.0 * n) if n else 1e-6
        else:
            floor = max(1e-12, 1e-6 * abs(p))
        ratios[key] = max(c, floor) / max(p, floor)
    values = np.array(list(ratios.values()), dtype=float)
    worst = max(ratios, key=ratios.get)
    return {"ratio": float(values.mean()), "worst": float(values.max()), "worst_object": worst,
            "best": float(values.min()), "objects": len(values),
            "better": int(np.sum(values < 1.0 - 1e-12)), "per_object": {k: round(v, 4) for k, v in ratios.items()}}
