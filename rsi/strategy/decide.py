"""Launch decision table (spec 5.2 steps 1-9), weak-evidence rule (5.3) and the final choice.

``decide`` is pure program logic over race results. ``choose`` lets the driver model pick from
the eligible set after platform measurement; a pick outside that set is replaced by the top
eligible candidate. A missing or differing platform value removes that candidate; on the top candidate it
keeps the parent.
"""
from __future__ import annotations

import numpy as np

from . import backend as B
from . import llm


def weak_support(entry: dict, parent: dict, task) -> dict:
    """Spec 5.3: most new validation rows improve AND the training holdout points the same way."""
    rows_c, rows_p = entry.get("per_row_new"), parent.get("per_row_new")
    out = {"rows_better": None, "rows": 0, "holdout_better": None, "ok": False}
    if rows_c is not None and rows_p is not None and len(rows_c) == len(rows_p) and len(rows_c):
        better = int(np.sum(np.asarray(rows_c) < np.asarray(rows_p)))
        out.update(rows_better=better, rows=len(rows_c))
        majority = better * 2 > len(rows_c)
    else:
        majority = False
    hc, hp = entry.get("holdout"), parent.get("holdout")
    holdout_ok = B.finite(hc) and B.finite(hp) and hc < hp
    out["holdout_better"] = bool(holdout_ok) if B.finite(hc) and B.finite(hp) else None
    small_ok = True
    if task.kind == "classification":
        # Small samples: accuracy and macro F1 on the new rows must both not get worse.
        mc, mp = (entry.get("metrics") or {}).get("new") or {}, (parent.get("metrics") or {}).get("new") or {}
        for key in ("accuracy", "metric"):
            if B.finite(mc.get(key)) and B.finite(mp.get(key)):
                worse = mc[key] < mp[key] if (key == "accuracy" or task.higher_is_better) else mc[key] > mp[key]
                small_ok = small_ok and not worse
        out["accuracy_and_f1_not_worse"] = small_ok
    out["ok"] = bool(majority and holdout_ok and small_ok)
    return out


def error_form(metric, task):
    """The primary metric as an error (lower is better): 1 - metric for a higher-is-better metric, else itself."""
    if not B.finite(metric):
        return None
    return 1.0 - float(metric) if task.higher_is_better else float(metric)


def _floor(task, rows, scale) -> float:
    """Smallest error a ratio divides by: half a row for classification (1 / (2 n)), else a tiny share of scale."""
    if task.kind == "classification":
        return 1.0 / (2.0 * rows) if rows else 1e-6
    return max(1e-12, 1e-6 * abs(scale)) if B.finite(scale) else 1e-12


def error_ratio(candidate, parent, floor) -> float | None:
    """Candidate error over parent error, both floored (the parent sits at exactly 1.0)."""
    if not (B.finite(candidate) and B.finite(parent)):
        return None
    return max(float(candidate), floor) / max(float(parent), floor)


def _rows(entry, key) -> int | None:
    n = ((entry.get("metrics") or {}).get(key) or {}).get("n")
    if isinstance(n, (int, float, np.integer)) and n > 0:
        return int(n)
    rows = entry.get("per_row_new")
    return len(rows) if key == "new" and rows is not None and len(rows) else None


def blended_terms(entry, parent, task, new_rows=None) -> tuple[float | None, float | None]:
    """(new-row error ratio, holdout error ratio or None) relative to the parent, in the task's error form.

    New rows: error form of the primary metric (classification 1 - metric, regression the error). Holdout:
    the error form of the holdout primary metric when both sides have it, else the holdout error (error rate
    or RMSE). Each ratio floors both errors at half a row (classification) or 1e-6 of the parent's error.
    """
    ec = error_form(((entry.get("metrics") or {}).get("new") or {}).get("metric"), task)
    ep = error_form(((parent.get("metrics") or {}).get("new") or {}).get("metric"), task)
    rows = _rows(parent, "new") or new_rows
    new_ratio = error_ratio(ec, ep, _floor(task, rows, ep))
    hold = None
    if B.finite(entry.get("holdout_metric")) and B.finite(parent.get("holdout_metric")):
        hc, hp = error_form(entry["holdout_metric"], task), error_form(parent["holdout_metric"], task)
    else:
        hc, hp = entry.get("holdout"), parent.get("holdout")
    if B.finite(hc) and B.finite(hp):
        hold = error_ratio(hc, hp, _floor(task, parent.get("holdout_rows"), hp))
    return new_ratio, hold


def _rank_value(entry, parent, basis, blend, task=None, new_rows=None):
    """Lower is better. basis "all": all-row primary metric. basis "new": new-row primary metric; with medium
    or weak evidence (blend) the mean of the new-row error ratio and the holdout error ratio (parent = 1.0).
    A blended entry without a holdout term gets its new-row ratio alone (``decide`` orders it after the rest)."""
    if basis == "all":
        return entry["loss"].get("all")
    value = entry["loss"].get("new")
    if value is None:
        return entry["loss"].get("all")
    if blend and task is not None:
        new_ratio, hold = blended_terms(entry, parent, task, new_rows)
        if new_ratio is None:
            return None
        return new_ratio if hold is None else 0.5 * new_ratio + 0.5 * hold
    return value


def primary_gain(entry, parent, task, key: str = "new"):
    """Relative improvement of the primary metric on ``key`` rows, as a drop of its error form."""
    mc = ((entry.get("metrics") or {}).get(key) or {}).get("metric")
    mp = ((parent.get("metrics") or {}).get(key) or {}).get("metric")
    if not (B.finite(mc) and B.finite(mp)):
        return None
    ec, ep = (1.0 - mc, 1.0 - mp) if task.higher_is_better else (mc, mp)
    if ep <= 1e-12:
        return 0.0 if ec <= 1e-12 else -float("inf")
    return (ep - ec) / ep


def drift_tier(results: list[dict], report: dict, th: dict, task=None) -> tuple[str, list[str]]:
    """Spec 5.2 step 2: jump tier when ANY condition holds, else mild. Needs new validation rows.

    (a) parent new/old error ratio >= drift_ratio; (b) clearly worse than the previous stage;
    (c) the check-up flags new_device; (d) some trained candidate (plain included) cuts the new-row
    primary metric (error form, classification 1 - metric) by more than large_new_gain.
    """
    reasons = []
    if not (report.get("rows") or {}).get("new_validation", 1):
        return "mild", ["no new validation rows"]
    ratio = report.get("drift_ratio")
    if B.finite(ratio) and ratio >= th["drift_ratio"]:
        reasons.append(f"new/old error ratio {ratio:.2f} >= {th['drift_ratio']:g}")
    if report.get("stage_worse"):
        reasons.append("new-row error clearly worse than the previous stage")
    if "new_device" in report.get("flags", []):
        reasons.append("check-up flags new_device (new rows far from the old training rows)")
    parent = next((r for r in results if r["kind"] == "parent"), None)
    if parent is not None:
        for entry in results:
            if entry["kind"] != "train" or not entry.get("ok") or not entry.get("qualified"):
                continue
            if task is not None:
                # Same yardstick as the step-6 gate: the task's primary metric in its error form.
                gain, what = primary_gain(entry, parent, task), f"new-row {task.metric} error form"
            else:
                p_new, e_new = parent["error"].get("new"), entry["error"].get("new")
                gain = (p_new - e_new) / p_new if B.finite(p_new) and p_new > 0 and B.finite(e_new) else None
                what = "new-row error"
            if B.finite(gain) and gain > th["large_new_gain"]:
                reasons.append(f"{entry['name']} cuts the {what} by {gain:.0%} (> {th['large_new_gain']:.0%})")
                break
    if report.get("tier") == "jump" and not reasons:
        reasons.append("check-up report tier jump")
    return ("jump" if reasons else "mild"), reasons or ["no jump condition holds"]


def rank_basis(parent, report, tier, evidence, th) -> tuple[str, str]:
    """Step 5 basis: "new" (new-row primary metric) or "all", with the reason.

    Jump tier: new rows. Mild tier by mild_rank: "all" (default) all rows; "new" new rows; "strong" new rows only
    with strong evidence; "medium" new rows with strong or medium evidence. Without new validation rows: all rows.
    """
    rows = (report.get("rows") or {}).get("new_validation")
    count = f" ({rows} new validation rows)" if isinstance(rows, (int, np.integer)) else ""
    if not B.finite(parent["loss"].get("new")):
        return "all", "no new validation rows"
    if tier == "jump":
        return "new", "jump tier" + count
    mode = th.get("mild_rank", "all")
    if mode == "new":
        return "new", f"mild tier, mild_rank new, {evidence} evidence" + count
    if mode == "strong" and evidence == "strong" or mode == "medium" and evidence in ("strong", "medium"):
        return "new", f"{evidence} evidence" + count
    if mode in ("strong", "medium"):
        return "all", f"{evidence} evidence below mild_rank {mode}" + count
    return "all", "mild tier, mild_rank all"


FORWARD_DEFAULTS = {"forward_min_gain": 0.003, "forward_tolerance": 0.003, "forward_worst_cap": 1.35,
                    "forward_shift_gain": 0.3, "forward_shift_cap": 2.0, "forward_new_weight_jump": 0.5,
                    "forward_new_weight_mild": 0.25}
TAIL_DEFAULTS = {"tail_median_floor": -0.02, "tail_p25_floor": -0.15, "tail_p10_floor": -1.0}
FRESH_DEFAULTS = {"fresh_tolerance": 0.05}


def fresh_reason(entry, parent, task, th, n_old=None, forward_row=None) -> str | None:
    """Threshold fresh_ties (classification, the round in which new rows arrive): may a trained candidate that did
    not beat the parent still replace it?

    A handful of new validation rows saturates a classification metric: once the parent gets them right, no
    candidate can measure better, although only the candidates have been fitted on the rows that just arrived, and
    the stage's model is examined on the objects that arrive next. Such a candidate qualifies when nothing measured
    speaks against it:

    * new rows: primary metric and error rate not worse than the parent's;
    * training holdout (when both sides have one): error ratio at most 1 + fresh_tolerance;
    * old validation rows: error rate at most the parent's plus the larger of fresh_tolerance (relative) and
      mild_old_floor rows;
    * probe objects (forward ranking): loss ratio at most 1 + fresh_tolerance, no object beyond forward_worst_cap.

    Returns None when the candidate qualifies, else the reason."""
    if task.kind != "classification":
        return "regression task"
    if entry.get("kind") != "train":
        return "not trained this round"
    tol = float(th.get("fresh_tolerance", FRESH_DEFAULTS["fresh_tolerance"]))
    mc = ((entry.get("metrics") or {}).get("new") or {}).get("metric")
    mp = ((parent.get("metrics") or {}).get("new") or {}).get("metric")
    if not (B.finite(mc) and B.finite(mp)):
        return "no new-row measurement"
    if error_form(mc, task) > error_form(mp, task) + 1e-12:
        return "new-row metric worse than the parent"
    e_new, p_new = entry["error"].get("new"), parent["error"].get("new")
    if B.finite(e_new) and B.finite(p_new) and e_new > p_new + 1e-12:
        return "new-row error rate worse than the parent"
    _, hold = blended_terms(entry, parent, task)
    if hold is not None and hold > 1.0 + tol + 1e-12:
        return f"holdout error ratio {hold:.3f} above {1.0 + tol:.3f}"
    e_old, p_old = entry["error"].get("old"), parent["error"].get("old")
    if B.finite(e_old) and B.finite(p_old):
        floor = float(th.get("mild_old_floor", 0) or 0) / n_old if n_old else 0.0
        if e_old > p_old + max(tol * p_old, floor) + 1e-12:
            return "old-row error rate worse than the parent beyond the allowance"
    if forward_row is not None:
        ratio, worst = forward_row.get("forward_ratio"), forward_row.get("forward_worst")
        if not B.finite(ratio):
            return "no probe-object measurement"
        if ratio > 1.0 + tol + 1e-12:
            return f"probe-object loss ratio {ratio:.3f} above {1.0 + tol:.3f}"
        cap = float(th.get("forward_worst_cap", FORWARD_DEFAULTS["forward_worst_cap"]))
        if B.finite(worst) and worst > cap + 1e-12:
            return f"a probe object gets worse than x{cap:g}"
    return None


def tail_gate(entry, parent, report, th, seed: int = 0) -> tuple[dict | None, str | None]:
    """Threshold tail_guard (regression with at least six probe objects): simulated exams on the probe objects
    (objects.exam_stats) with an asymmetric exponential penalty that the worst rows dominate. The penalty scale is
    10 when the platform reports such a score for the task (report "asymmetric"), else an eighth of the training
    label spread. A candidate is gated when its penalty log-ratio against the parent has a median below
    tail_median_floor, a lower quartile below tail_p25_floor or a lowest decile below tail_p10_floor: its worst
    rows on unseen objects are worse than the parent's in the typical exam, in a quarter of the exams, or by a
    factor of e in a tenth of them. Returns (stats or None, reason or None)."""
    if not th.get("tail_guard", False):
        return None, None
    from .objects import exam_stats
    spread = (report.get("target") or {}).get("std")
    scale = 10.0 if report.get("asymmetric") or not B.finite(spread) or spread <= 0 else float(spread) / 8.0
    stats = exam_stats(entry.get("signed_all"), parent.get("signed_all"), parent.get("probe_info") or {}, seed=seed,
                       scale=scale)
    if stats is None:
        return None, None
    floor_m, floor_q, floor_p = (float(th.get(k, TAIL_DEFAULTS[k])) for k in
                                 ("tail_median_floor", "tail_p25_floor", "tail_p10_floor"))
    shown = {k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()}
    if (stats["penalty_log_median"] < floor_m or stats["penalty_log_p25"] < floor_q
            or stats["penalty_log_p10"] < floor_p):
        return shown, (f"asymmetric-score exams worse than the parent (log-ratio median {stats['penalty_log_median']:+.3f}, "
                       f"lower quartile {stats['penalty_log_p25']:+.3f}, lowest decile {stats['penalty_log_p10']:+.3f}; "
                       f"floors {floor_m:+.2f} / {floor_q:+.2f} / {floor_p:+.2f})")
    return shown, None


AFFINE_GATE_DEFAULTS = {"affine_gate_gain": 0.0, "affine_gate_worst": None, "affine_arrival_evidence": ["weak"]}


def picked_on_probe(entry) -> dict | None:
    """The applied output_affine record of a trained candidate (its pair was picked on the probe objects), else None."""
    trained = entry.get("trained")
    for record in getattr(trained, "history", None) or []:
        if isinstance(record, dict) and record.get("post") == "output_affine" and record.get("applied"):
            return record
    return None


def affine_gate(entry, report, has_new, th) -> str | None:
    """Threshold affine_gate_gain (default 0 = off): in a round with new validation rows whose evidence level is in
    affine_arrival_evidence (default ["weak"]), a candidate whose output_affine pair was picked on the probe objects
    is measured on those same objects, so its probe ratio must beat the parent by affine_gate_gain (ratio at most
    1 - gain) and, with affine_gate_worst, no probe object may end above that multiple. The first stage (no new
    validation rows) is left as it is. Returns the gate reason, or None."""
    need = float(th.get("affine_gate_gain", 0.0) or 0.0)
    if need <= 0 or not has_new or picked_on_probe(entry) is None:
        return None
    if report.get("evidence") not in tuple(th.get("affine_arrival_evidence", AFFINE_GATE_DEFAULTS["affine_arrival_evidence"])):
        return None
    fw = entry.get("forward") or {}
    ratio, worst = fw.get("ratio"), fw.get("worst")
    if not B.finite(ratio) or ratio > 1.0 - need + 1e-12:
        return (f"output_affine pair picked on the probe objects beats the parent there by less than {need:.1%} "
                f"(ratio {ratio if B.finite(ratio) else float('nan'):.4f}, {report.get('evidence')} evidence)")
    cap = th.get("affine_gate_worst")
    if cap is not None and B.finite(worst) and worst > float(cap) + 1e-12:
        return (f"output_affine pair picked on the probe objects leaves probe object {fw.get('worst_object')} at "
                f"x{worst:.2f} (cap x{float(cap):g}, {report.get('evidence')} evidence)")
    return None


SHIFT_TOOLS = ("new_shift", "new_shift_half")   # output shift by the arrived objects' mean error (rsi.tools.extra_c)
SHIFT_DEFAULTS = {"forward_shift_tolerance": 0.005}


def shift_rank(row, term, ratio, worst, cfg, th, spoiled) -> dict:
    """Clause of forward_rank for the output-shift tools (rounds with new validation rows).

    For a constant output shift, a lower new-row error is the same as a smaller absolute mean error on those rows
    (mean squared error changes by delta^2 + 2 delta b), so the clause asks: new-row term below 1; probe ratio at
    most 1 + forward_shift_tolerance; no probe object above forward_worst_cap. Eligible shifts rank by the new-row
    term; the rule "clearly better than the parent" does not apply to them."""
    tol = float(th.get("forward_shift_tolerance", SHIFT_DEFAULTS["forward_shift_tolerance"]))
    row["shift_tolerance"] = tol
    if not term < 1.0 - 1e-12:
        return {"status": "gated", "row": row, "why": f"new rows not better than the parent (term {term:.4f}, output shift)"}
    if ratio > 1.0 + tol + 1e-12:
        return {"status": "gated", "row": row,
                "why": f"probe objects worse than the parent (ratio {ratio:.4f} > {1.0 + tol:.4f}, output shift)"}
    if worst > cfg["forward_worst_cap"]:
        return {"status": "gated", "row": row, "why": spoiled}
    return {"status": "ok", "rank": term, "row": row}


def forward_rank(entry, parent, task, tier, has_new, blend, new_rows, th) -> dict:
    """Ranking under threshold rank_forward: how a candidate does on objects it never trained on.

    The platform measures the artifact of a stage on the objects of the next stage, so the ranking value is built
    from the candidate/parent loss ratio over the probe objects (validation objects without a training row;
    parent = 1.0, every object counts the same).

    * No new validation rows (first stage): rank = probe ratio. Eligible when it beats the parent by
      forward_min_gain and no single probe object gets worse than forward_worst_cap times its parent loss.
    * New validation rows: the new-row term (new-row error ratio, blended with the training holdout ratio below
      strong evidence) must not exceed 1 (the objects just released do not get worse). The probe ratio may not
      exceed 1 + forward_tolerance, unless the new-row term improves by forward_shift_gain or more: such a shift
      of the data allows a probe ratio up to forward_shift_cap. rank = w * new-row term + (1 - w) * probe ratio
      with w = forward_new_weight_jump (jump tier) or forward_new_weight_mild.

    Returns {"status": "ok" | "gated" | "disqualified", "why", "rank", "row"}.
    """
    cfg = {k: float(th.get(k, v)) for k, v in FORWARD_DEFAULTS.items()}
    fw = entry.get("forward")
    if not fw or not B.finite(fw.get("ratio")):
        return {"status": "disqualified", "why": "no probe-object measurement", "row": {}}
    ratio, worst = float(fw["ratio"]), float(fw["worst"])
    row = {"forward_ratio": ratio, "forward_worst": worst, "forward_objects": fw.get("objects")}
    spoiled = f"probe object {fw.get('worst_object')} loss x{worst:.2f} exceeds x{cfg['forward_worst_cap']:g}"
    if not has_new:
        if ratio > 1.0 - cfg["forward_min_gain"]:
            return {"status": "gated", "row": row,
                    "why": f"probe objects not better than the parent by {cfg['forward_min_gain']:.1%} (ratio {ratio:.4f})"}
        if worst > cfg["forward_worst_cap"]:
            return {"status": "gated", "row": row, "why": spoiled}
        return {"status": "ok", "rank": ratio, "row": row}
    new_ratio, hold = blended_terms(entry, parent, task, new_rows)
    if new_ratio is None:
        return {"status": "disqualified", "why": "no new-row measurement", "row": row}
    term = new_ratio if (not blend or hold is None) else 0.5 * new_ratio + 0.5 * hold
    shift = (1.0 - term) >= cfg["forward_shift_gain"]
    row.update(new_ratio=new_ratio, holdout_ratio=hold, new_term=term, shift=bool(shift))
    if entry.get("tool") in SHIFT_TOOLS:
        return shift_rank(row, term, ratio, worst, cfg, th, spoiled)
    if term > 1.0 + 1e-12:
        return {"status": "gated", "row": row, "why": f"new rows not better than the parent (term {term:.4f})"}
    limit = cfg["forward_shift_cap"] if shift else 1.0 + cfg["forward_tolerance"]
    if ratio > limit + 1e-12:
        return {"status": "gated", "row": row,
                "why": f"probe objects worse than the parent (ratio {ratio:.4f} > {limit:.4f}"
                       + (", data shift allowance)" if shift else ")")}
    if not shift and worst > cfg["forward_worst_cap"]:
        return {"status": "gated", "row": row, "why": spoiled}
    weight = cfg["forward_new_weight_jump"] if tier == "jump" else cfg["forward_new_weight_mild"]
    rank = weight * term + (1.0 - weight) * ratio
    row["forward_weight"] = weight
    if rank > 1.0 - cfg["forward_min_gain"] * (1.0 - weight):
        return {"status": "gated", "row": row, "why": f"not better than the parent (rank {rank:.4f})"}
    return {"status": "ok", "rank": rank, "row": row}


def decide(results: list[dict], report: dict, task, thresholds: dict | None = None) -> dict:
    th = thresholds or B.thresholds()
    parent = next(r for r in results if r["kind"] == "parent")
    evidence = report["evidence"]  # step 1 comes from the check-up report
    tier, tier_reasons = drift_tier(results, report, th, task)  # step 2
    basis, rank_reason = rank_basis(parent, report, tier, evidence, th)  # step 5 basis
    blend = basis == "new" and evidence != "strong" and B.finite(parent.get("holdout"))
    new_rows = (report.get("rows") or {}).get("new_validation")
    parent_rank = _rank_value(parent, parent, basis, blend, task, new_rows)
    # Threshold rank_forward: rank by the probe objects (see forward_rank) whenever the parent has them measured.
    forward_on = bool(th.get("rank_forward", False)) and bool(parent.get("object_loss"))
    has_new = B.finite(parent["loss"].get("new"))
    if forward_on:
        blend = has_new and evidence != "strong" and B.finite(parent.get("holdout"))
        parent_rank = 1.0
    jump_rule = th.get("jump_rule", "gain")
    margin = float(th.get("tool_margin", 0.0) or 0.0)
    out = {"tier": tier, "tier_reasons": tier_reasons, "evidence": evidence, "metric": task.metric,
           "basis": basis, "blend": blend, "no_holdout": [],
           "rank_basis": ("new-row primary metric" + (" error ratio blended with the holdout error ratio (both "
                                                      "relative to the parent, parent = 1)" if blend else "")
                          if basis == "new" else "all-row primary metric") + f": {rank_reason} (tier {tier}, mild_rank "
                          f"{th.get('mild_rank', 'all')})", "rank_reason": rank_reason,
           "flags": list(report.get("flags", [])), "disqualified": {}, "blocked": {},
           "gated": {}, "table": [], "eligible": [], "shrink": {}, "weak_support_required": {}, "thresholds": {k: th.get(k) for k in (
               "drift_ratio", "large_new_gain", "mild_rank", "mild_old_rule", "mild_old_tolerance", "mild_old_floor", "mild_tradeoff_k",
               "jump_old_cap", "jump_new_gain", "jump_rule", "jump_tradeoff_k", "tool_margin", "evidence_strong", "evidence_medium", "weak_shrink", "shrink_evidence",
               "shrink_alphas", "platform_rel_tol", "platform_abs_tol", "max_submit")}}
    p_old, p_new = parent["error"].get("old"), parent["error"].get("new")
    floor_rows = float(th.get("mild_old_floor", 0) or 0)  # item 2.4, classification mild tier only
    n_old = _rows(parent, "old")
    if n_old is None:
        rows = report.get("rows") or {}
        n_old = int(rows.get("validation", 0) or 0) - int(rows.get("new_validation", 0) or 0)
        n_old = n_old if n_old > 0 else None
    plain = next((r for r in results if r.get("tool") == "plain" and r["kind"] == "train"), None)
    ranks = {}
    # Threshold fresh_ties applies to the round in which rows arrive: in a retry or follow-up round of the same
    # stage the parent has already been fitted on them, and the usual rules decide.
    fresh_on = (bool(th.get("fresh_ties", False)) and has_new and task.kind == "classification"
                and not report.get("retry"))
    fresh = {}
    for entry in results:
        if entry["kind"] == "parent":
            continue
        name = entry["name"]
        row = {"name": name, "kind": entry["kind"], "tool": entry.get("tool")}
        out["table"].append(row)
        # Step 3: qualification.
        if not entry.get("ok") or not entry.get("qualified"):
            out["disqualified"][name] = entry.get("error_text") or "; ".join(entry.get("checks", [])) or "failed checks"
            continue
        e_old, e_new = entry["error"].get("old"), entry["error"].get("new")
        row.update(old_change=B.rel(e_old, p_old), new_change=B.rel(e_new, p_new))
        # Step 4: block on old-row damage. Under rank_forward the pooled old-row limits of both tiers give way to
        # the per-object limits of forward_rank (probe ratio, worst object); only the jump_old_cap multiple stays.
        if e_old is not None and p_old is not None:
            if tier == "mild" and not forward_on:
                allowed = float(th["mild_old_tolerance"])
                if th.get("mild_old_rule", "cap") == "tradeoff":
                    # Allowed old-row loss grows with the new-row gain: max(tolerance, k * new-row improvement).
                    new_gain = -B.rel(e_new, p_new) if B.finite(e_new) and B.finite(p_new) else 0.0
                    allowed = max(allowed, float(th["mild_tradeoff_k"]) * max(0.0, new_gain or 0.0))
                row["old_allowed"] = allowed
                rise = allowed * p_old
                floor_note = ""
                if task.kind == "classification" and floor_rows > 0:
                    # Item 2.4: absolute floor in error-rate units, mild_old_floor rows out of the old validation
                    # rows; the allowed rise is the larger of the relative and the absolute allowance.
                    floor_rise = floor_rows / n_old if n_old else 0.0
                    row.update(old_allowed_abs=max(rise, floor_rise), old_floor_abs=floor_rise, old_rows=n_old)
                    out.setdefault("old_allowance", {})[name] = {"relative_abs": round(rise, 6), "floor_abs": round(floor_rise, 6),
                                                                 "old_rows": n_old, "used": "floor" if floor_rise > rise else "relative"}
                    if floor_rise > rise:
                        rise = floor_rise
                        floor_note = f", floor {floor_rows:g}/{n_old} old rows"
                limit = p_old + rise if floor_note else p_old * (1 + allowed)  # default: the original bound
                if e_old > limit + 1e-12:
                    shown = (f"+{allowed:.1%}" if not floor_note else
                             f"+{rise:.4f} error rate{floor_note}")
                    out["blocked"][name] = (f"old-row error {B.rel(e_old, p_old):+.1%} exceeds {shown} "
                                            f"(mild tier, rule {th.get('mild_old_rule', 'cap')})")
                    continue
            if (tier == "jump" or forward_on) and e_old > th["jump_old_cap"] * p_old + 1e-12:
                out["blocked"][name] = (f"old-row error {e_old / max(p_old, 1e-12):.2f}x exceeds {th['jump_old_cap']:g}x "
                                        f"({'jump tier' if tier == 'jump' else 'pooled old-row cap'})")
                continue
            if tier == "jump" and jump_rule == "tradeoff" and not forward_on:
                # No flat new-row gain gate; the allowed old-row loss grows with the new-row primary gain
                # (classification: 1 - metric), max(tolerance, k * gain), always inside the jump_old_cap multiple.
                gain = primary_gain(entry, parent, task)
                allowed = max(float(th["mild_old_tolerance"]),
                              float(th.get("jump_tradeoff_k", 1.0)) * max(0.0, gain if B.finite(gain) else 0.0))
                row["old_allowed"] = allowed
                if e_old > p_old * (1 + allowed) + 1e-12:
                    out["blocked"][name] = (f"old-row error {B.rel(e_old, p_old):+.1%} exceeds +{allowed:.1%} "
                                            f"(jump tier, rule tradeoff, new-row gain "
                                            f"{0.0 if not B.finite(gain) else gain:.1%})")
                    continue
        if forward_on:
            verdict = forward_rank(entry, parent, task, tier, has_new, blend, new_rows, th)
            row.update(verdict["row"])
            if verdict["status"] == "ok":
                tail, why = tail_gate(entry, parent, report, th, seed=int(report.get("stage") or 0))
                if tail is not None:
                    row["tail"] = tail
                if why is not None and entry.get("tool") in SHIFT_TOOLS:
                    row["tail_not_applied"] = why    # output shifts are judged by the probe RMSE ratio (shift_rank)
                    why = None
                if why is not None:
                    verdict = {"status": "gated", "why": why, "row": {}}
            if verdict["status"] == "ok":
                why = affine_gate(entry, report, has_new, th)
                if why is not None:
                    row["affine_gate"] = True
                    verdict = {"status": "gated", "why": why, "row": {}}
            if verdict["status"] == "ok":
                row["rank_value"] = float(verdict["rank"])
                ranks[name] = float(verdict["rank"])
            else:
                out["gated" if verdict["status"] == "gated" else "disqualified"][name] = verdict["why"]
                if fresh_on and verdict["status"] == "gated" and fresh_reason(entry, parent, task, th, n_old, row) is None:
                    fresh[name] = entry
            continue
        # Step 5: ranking value.
        rank = _rank_value(entry, parent, basis, blend, task, new_rows)
        row["rank_value"] = None if rank is None else float(rank)
        if rank is None or not B.finite(rank):
            out["disqualified"][name] = "no ranking measurement"
            continue
        if blend:
            new_ratio, hold = blended_terms(entry, parent, task, new_rows)
            row.update(new_ratio=new_ratio, holdout_ratio=hold)
            if hold is None:
                # No holdout term (e.g. an isolated model-written tool): ranked by the new-row ratio alone and
                # ordered after every candidate that has one and after an eligible plain.
                row["holdout_term"] = False
        # Step 6: thresholds against the parent (and plain for tools).
        if not rank < parent_rank - 1e-12:
            out["gated"][name] = "not better than the parent"
            if fresh_on and fresh_reason(entry, parent, task, th, n_old) is None:
                fresh[name] = entry
            continue
        if tier == "jump":
            # New-row improvement on the task's primary metric (classification: relative drop of 1 - metric,
            # e.g. 1 - macro F1; regression: relative drop of the error metric, as before).
            gain = primary_gain(entry, parent, task)
            row["new_gain"] = gain
            if not (B.finite(gain) and gain > 0):
                # Jump-tier floor under both rules: the new rows themselves must get better.
                out["gated"][name] = (f"new-row {task.metric} not better than the parent "
                                      f"({0 if not B.finite(gain) else gain:+.1%}, jump tier floor)")
                if fresh_on and fresh_reason(entry, parent, task, th, n_old) is None:
                    fresh[name] = entry
                continue
            if jump_rule != "tradeoff" and (gain is None or gain < th["jump_new_gain"]):
                out["gated"][name] = f"new-row improvement {0 if gain is None else gain:.1%} below {th['jump_new_gain']:.0%}"
                continue
        if evidence == "weak":
            # Spec 5.3 guards the trade "new rows better, old rows worse, little evidence". The support
            # requirement applies only when the old-row error rises or the all-row metric is not better.
            l_all, p_all = entry["loss"].get("all"), parent["loss"].get("all")
            no_trade = (e_old is not None and p_old is not None and e_old <= p_old + 1e-12
                        and B.finite(l_all) and B.finite(p_all) and l_all < p_all - 1e-12)
            row["weak_support_required"] = not no_trade
            out["weak_support_required"][name] = not no_trade
            if not no_trade:
                support = weak_support(entry, parent, task)
                row["weak_support"] = support
                if not support["ok"]:
                    out["gated"][name] = "weak evidence without 5.3 support (old-row error rises or all rows not better)"
                    continue
        ranks[name] = float(rank)
        if row.get("holdout_term") is False:
            out["no_holdout"].append(name)
    if fresh_on and not ranks and fresh:
        # Threshold fresh_ties: nothing beat the parent, and some candidates fitted on the rows that just arrived
        # are not worse on any measured count (fresh_reason). The one with the lowest all-row loss is taken; ties
        # go to the rule candidates in their order, then to plain.
        listed = [str(c.get("tool")) for c in th.get("rule_candidates") or []]

        def fresh_key(item):
            tool = item.get("tool")
            place = listed.index(tool) if tool in listed else len(listed) + (0 if tool == "plain" else 1)
            value = item["loss"].get("all")
            return (round(float(value), 12) if B.finite(value) else float("inf"), place, item["name"])
        pick = min(fresh.values(), key=fresh_key)["name"]
        ranks[pick] = float(parent_rank) if B.finite(parent_rank) else 1.0
        out["fresh"] = {"selected": pick, "candidates": sorted(fresh), "was_gated": out["gated"].pop(pick, None),
                        "fresh_tolerance": float(th.get("fresh_tolerance", FRESH_DEFAULTS["fresh_tolerance"])),
                        "why": "no candidate beat the parent; this one is fitted on the rows that just arrived and is "
                               "not worse on the new rows, the old rows, the holdout or the probe objects"}
        for row in out["table"]:
            if row["name"] == pick:
                row.update(fresh=True, rank_value=ranks[pick])
    # Tools rank ahead of plain only when better than plain too: sorting by the same value does that. With
    # tool_margin > 0 a non-plain candidate goes ahead of an eligible plain only when its rank value beats plain's
    # by at least tool_margin * |plain rank value|; inside that margin it stays eligible, ordered after plain.
    plain_name = (plain or {}).get("name")
    # Threshold rule_first: the rule candidates (threshold rule_candidates) carry settings validated beforehand, so
    # the tool margin does not hold them behind plain, and on equal ranking values they go first.
    ruled = set()
    if th.get("rule_first", False):
        listed = {str(c.get("tool")) for c in th.get("rule_candidates") or []}
        ruled = {r["name"] for r in results if r["kind"] == "train" and r.get("tool") in listed and r["name"] in ranks}
    within = set()
    if margin > 0 and plain_name in ranks:
        base = ranks[plain_name]
        within = {n for n in ranks if n != plain_name and n not in ruled
                  and base - margin * abs(base) < ranks[n] < base}
    for row in out["table"]:
        if row["name"] in within:
            row["within_tool_margin"] = True
    missing = set(out["no_holdout"]) - {plain_name}
    order = sorted(ranks, key=lambda n: (n in missing, ranks[plain_name] if n in within else ranks[n],
                                         0 if n in ruled else 1 if n == plain_name else 2, ranks[n]))
    if forward_on:
        probe = parent.get("probe") or {}
        out["basis"] = "forward"
        out["forward"] = {"objects": probe.get("objects"), "rows": probe.get("rows"), "new_rows": bool(has_new),
                          **{k: float(th.get(k, v)) for k, v in FORWARD_DEFAULTS.items()}}
        out["rank_basis"] = ("probe objects (validation objects without a training row): candidate/parent loss ratio, "
                             "every object counts the same" + (", combined with the new-row term" if has_new else "")
                             + f" (tier {tier})")
        out["rank_reason"] = "threshold rank_forward"
    out["eligible"] = order
    out["top"] = order[0] if order else None
    out["submit"] = [n for n in order if next(r for r in results if r["name"] == n)["kind"] == "train"][:int(th["max_submit"])]
    out["parent_rank"] = float(parent_rank) if B.finite(parent_rank) else None
    out["ranks"] = ranks
    return out


def platform_value(summary) -> dict:
    """Numeric metrics in a platform candidate summary ({"metrics": {...}} or nested)."""
    if not isinstance(summary, dict):
        return {}
    for key in ("metrics", "summary", "validation", "current_validation"):
        if isinstance(summary.get(key), dict):
            found = platform_value(summary[key])
            if found:
                return found
    return {k: float(v) for k, v in summary.items() if B.finite(v)}


def consistent(local: float | None, remote: float | None, th: dict) -> bool:
    """True when both values exist and agree within tolerance; a missing value is never consistent."""
    if not (B.finite(local) and B.finite(remote)):
        return False
    return abs(local - remote) <= th["platform_abs_tol"] + th["platform_rel_tol"] * abs(remote)


def check_value(name: str, metric: str, local, remote, th: dict) -> str | None:
    """Anomaly text for one platform/local comparison, or None when they agree."""
    if consistent(local, remote, th):
        return None
    if not (B.finite(local) and B.finite(remote)):
        return f"{name}: platform {metric} {remote} or local {local} missing"
    return f"{name}: platform {metric} {remote} differs from local {local}"


def choose(model_fn, decision: dict, platform: dict, *, notebook=None, max_output_tokens=None,
           thresholds=None, calls: list | None = None, round_index: int = 0) -> dict:
    """Final selection.

    platform: {"parent_artifact_id", "metric", "submitted": {name: {"artifact_id", "summary"}},
               "local": {name: local all-row primary metric}, "history": {name: artifact_id},
               "options": {name: compact measurements for the prompt}}
    """
    th = thresholds or B.thresholds()
    metric = platform.get("metric") or decision.get("metric")
    out = {"anomalies": [], "override": None, "call": None, "notes": [], "lesson": None, "excluded": []}
    artifact = {"parent": platform["parent_artifact_id"], **platform.get("history", {})}
    bad = set()
    for name, item in platform.get("submitted", {}).items():
        artifact[name] = item["artifact_id"]
        remote = platform_value(item.get("summary")).get(metric)
        local = platform.get("local", {}).get(name)
        item["platform_metric"] = remote
        problem = check_value(name, metric, local, remote, th)
        if problem:
            out["anomalies"].append(problem)
            bad.add(name)
    # A missing or differing value is an anomaly of that candidate: it leaves the options. Only an anomaly on
    # the table's top candidate keeps the parent; one on a lower submitted candidate does not void the top.
    top = decision.get("top", (decision.get("eligible") or [None])[0])
    mismatch = top in bad
    out["excluded"] = sorted(bad - {top})
    eligible = [n for n in decision.get("eligible", []) if n in artifact and n not in bad]
    # Threshold choice_margin: the model chooses among the candidates whose ranking value lies within this relative
    # margin of the table's first choice; a candidate the table ranks clearly lower is not offered.
    margin = th.get("choice_margin")
    if margin is not None and eligible:
        ranks = decision.get("ranks") or {}
        first = ranks.get(eligible[0])
        if B.finite(first):
            near = [n for n in eligible if B.finite(ranks.get(n))
                    and ranks[n] <= first + float(margin) * abs(first) + 1e-12]
            out["beyond_margin"] = [n for n in eligible if n not in near]
            eligible = near or eligible[:1]
    # Spec 5.2 step 8: with a non-empty eligible set the final choice is made inside it (the parent is not an
    # option); only an empty set (or a platform mismatch) keeps the parent.
    options = ["parent"] if mismatch or not eligible else eligible
    out["options"] = options
    pick, reason = options[0], None
    if eligible and not mismatch or calls is not None and not calls:
        shown = [dict(platform.get("options", {}).get(n, {}), name=n,
                      rank=(eligible.index(n) + 1 if n in eligible else None)) for n in options]
        messages = llm.choose_messages(shown, dict(decision, eligible=[n for n in eligible if not mismatch]), notebook,
                                       int(th["prompt_chars"]))
        call = llm.ask(model_fn, messages, max_tokens=int(th["choose_tokens"]),
                       max_output_tokens=max_output_tokens, step="choose")
        if calls is not None:
            calls.append(call)
        out["call"] = {k: call[k] for k in ("call_id", "seconds", "chars", "max_tokens")}
        reply = call["parsed"] if isinstance(call["parsed"], dict) else {}
        if not reply:
            # Incomplete JSON (e.g. cut at max_tokens): read the choice and reason fields that did arrive.
            # The choice still has to be one of the options below.
            reply = {k: v for k in ("choice", "reason") if (v := llm.salvage(call["text"], k)) is not None}
            if reply:
                out["salvaged"] = sorted(reply)
        out["raw"] = " ".join(call["text"].split())[:300]
        wanted = str(reply.get("choice") or "").strip()
        reason = str(reply.get("reason") or "").strip() or None
        if isinstance(reply.get("lesson"), dict):
            out["lesson"] = {k: str(reply["lesson"].get(k) or "")[:120] for k in ("symptom", "action", "effect")}
        out["notes"] = notebook.valid(reply.get("notes")) if notebook is not None else []
        if wanted in options:
            pick = wanted
        else:
            pick = options[0]
            out["override"] = {"wanted": wanted or None, "used": pick,
                               "why": "not in the eligible set" if wanted else "reply without a valid choice"}
    if mismatch:
        reason = (reason + "; " if reason else "") + ("kept the parent: platform metric of the top candidate "
                                                      "missing or differs from the local measurement")
    reason = reason or ("parent kept: no candidate passed the decision table" if pick == "parent" else f"{pick} selected")
    if out["excluded"] and not mismatch:
        reason += f"; left out after a platform anomaly: {', '.join(out['excluded'])}"
    out.update(selected=pick, artifact_id=artifact[pick], reason=reason)
    return out
