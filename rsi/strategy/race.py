"""Head-to-head race (spec section 2 step 3): every plan starts from the same parent.

``plain`` (standard continued training) always takes part. Each candidate is measured on the new,
old and all validation rows; with too few new validation rows a training-internal holdout of new
training rows is trained and measured as well. Plans that would exceed the compute budget are skipped.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from rsi.core.types import apply_switches

from . import backend as B


def plain_plan():
    """The control plan when the plan list lacks plain: same as the toolbox plain (shuffle seed 0)."""
    from rsi.core.types import TrainPlan
    return TrainPlan(tool="plain", params={}, seed=0)


def shuffle_seed(plan, parent) -> int:
    """The seed training actually shuffles with: the plan's seed, else the parent's own seed."""
    seed = getattr(plan, "seed", None) if plan is not None else None
    if seed is None and parent is not None:
        seed = (getattr(parent, "meta", None) or {}).get("seed")
    return int(seed or 0)


NEW_DATA_TOOLS = ("new_weight", "replay_mix")
FOCUS_PARAM = {"replay_mix": "new_fraction", "new_weight": "new_weight"}


def _focus_gate(ctx, th) -> tuple[dict, str | None]:
    """Shared trigger of the new-focus candidates: (record, reason not to add or None)."""
    info = {"added": False, "source": "new_focus"}
    train_new = np.asarray(ctx.train.new, bool)
    share = float(train_new.mean()) if len(train_new) else 0.0
    info.update(new_train_rows=int(train_new.sum()), new_share=round(share, 6),
                new_validation_rows=int(np.asarray(ctx.val.new, bool).sum()))
    if not train_new.any():
        return info, "no new training rows"
    if share >= float(th.get("new_focus_max_share", 0.15)):
        return info, f"new share {share:.1%} >= {float(th['new_focus_max_share']):.0%}"
    if not info["new_validation_rows"]:
        return info, "no new validation rows"
    # Threshold new_focus_mild_max_rows: on a large training set whose check-up reads mild drift, the new-data
    # candidates are left out (their cost is high there and a mild drift gives them little to win).
    limit = th.get("new_focus_mild_max_rows")
    if limit is not None and (getattr(ctx, "report", None) or {}).get("tier") == "mild" and len(train_new) > int(limit):
        return info, f"mild drift on {len(train_new)} training rows (> {int(limit)})"
    return info, None


def new_focus_plan(tools: dict, ctx, experiments: list, thresholds=None):
    """Rule-added candidate that emphasises the newly arrived rows (threshold new_focus, default off).

    Added when the training rows contain new rows (the ``new`` mask the tools use) whose share is below
    new_focus_max_share, the validation rows contain new rows, and the model planned neither new_weight nor
    replay_mix. The plan comes from the library tool new_focus_tool with new_focus_param as its main parameter,
    so it carries the tool's own sample weights. Returns (plan or None, record).
    """
    th = thresholds or B.thresholds()
    if not th.get("new_focus", False):
        return None, {"added": False, "why": "new_focus off"}
    name = str(th.get("new_focus_tool", "replay_mix"))
    gate, why = _focus_gate(ctx, th)
    info = dict(gate, tool=name)
    planned = sorted({e.get("tool") for e in experiments} & set(NEW_DATA_TOOLS))
    if planned:
        return None, dict(info, why=f"plan already has {planned[0]}")
    if why is not None:
        return None, dict(info, why=why)
    tool = tools.get(name)
    if tool is None:
        return None, dict(info, why="tool not in the library")
    key = FOCUS_PARAM.get(name) or next(iter(getattr(tool, "params", {}) or {}), None)
    params = {} if key is None else {key: float(th.get("new_focus_param", 0.3))}
    made = tool.plans(ctx, **params)
    if not made:
        return None, dict(info, why="tool not applicable")
    return made[0], dict(info, added=True, params=params, why="new rows below the share limit and no new-data tool planned")


def _equivalent(tool, wanted: dict, experiments: list, name: str) -> bool:
    """True when a model experiment of the same tool resolves to the same main parameter, epochs and lr_scale."""
    for experiment in experiments:
        if experiment.get("tool") != name:
            continue
        try:
            values, _ = tool.resolve(dict(experiment.get("params") or {}))
        except Exception:
            continue
        if all(k in values and abs(float(values[k]) - float(wanted[k])) <= 1e-9 for k in wanted):
            return True
    return False


VARIANT_SWITCHES = ("lr_schedule", "lr_floor", "weight_average")  # per-variant TrainPlan switches
WEIGHT_RANGE = (1.0, 30.0)  # NewWeight's new_weight range


def adaptive_share(p: float, share_min: float = 0.15, share_max: float = 0.5) -> dict:
    """Adaptive new-row weight (item 2.6): with new-train share p, target weight share s = clip(sqrt(p),
    share_min, share_max) and new_weight w = s (1 - p) / (p (1 - s)), clamped to the NewWeight range [1, 30]."""
    p = float(p)
    s = min(max(float(np.sqrt(max(p, 0.0))), float(share_min)), float(share_max))
    raw = s * (1.0 - p) / (p * (1.0 - s)) if 0.0 < p < 1.0 and s < 1.0 else WEIGHT_RANGE[0]
    w = min(max(raw, WEIGHT_RANGE[0]), WEIGHT_RANGE[1])
    return {"p": round(p, 6), "s": round(s, 6), "w_raw": round(float(raw), 6), "w": round(float(w), 6),
            "share_min": float(share_min), "share_max": float(share_max)}


def new_focus_plans(tools: dict, ctx, experiments: list, thresholds=None) -> tuple[list, list[dict]]:
    """All rule-added new-focus candidates: ([(label, plan)], [record per candidate]).

    With threshold new_focus_variants (a list of {"label", "tool", "param", "epochs", "lr_scale"}) each variant
    is added under the same trigger as new_focus_plan, unless a model experiment is an equivalent plan (same
    tool, main parameter, epochs and lr_scale). Without it the single new_focus_tool / new_focus_param candidate
    is used (label None).

    Optional variant fields: "lr_schedule", "lr_floor", "weight_average" go into that variant's TrainPlan;
    "share": "sqrt" (with "share_min" 0.15, "share_max" 0.5) replaces the fixed main parameter of new_weight by
    the adaptive weight of ``adaptive_share`` (p, s, w recorded in the note and the plan params). A variant with
    a switch or an adaptive share is never treated as equivalent to a model experiment (those carry neither).
    """
    th = thresholds or B.thresholds()
    variants = th.get("new_focus_variants")
    if not variants:
        plan, info = new_focus_plan(tools, ctx, experiments, th)
        return ([(None, plan)] if plan is not None else []), [info]
    if not th.get("new_focus", False):
        return [], [{"added": False, "why": "new_focus off"}]
    gate, why = _focus_gate(ctx, th)
    added, notes = [], []
    for variant in variants:
        label, name = str(variant.get("label")), str(variant.get("tool"))
        info = dict(gate, tool=name, label=label)
        tool = tools.get(name)
        if why is not None or tool is None:
            notes.append(dict(info, why=why or "tool not in the library"))
            continue
        key = FOCUS_PARAM.get(name) or next(iter(k for k in getattr(tool, "params", {}) or {}
                                                 if k not in ("epochs", "lr_scale", "seed")), None)
        params = {"epochs": int(variant.get("epochs", 5)), "lr_scale": float(variant.get("lr_scale", 1.0))}
        if key is not None and variant.get("param") is not None:
            params[key] = float(variant["param"])
        share = None
        if variant.get("share") is not None:
            if variant["share"] != "sqrt" or name != "new_weight":
                notes.append(dict(info, why=f"share {variant['share']!r} needs share 'sqrt' with tool new_weight"))
                continue
            share = adaptive_share(gate["new_share"], variant.get("share_min", 0.15), variant.get("share_max", 0.5))
            params["new_weight"] = share["w"]
        switches = {k: variant[k] for k in VARIANT_SWITCHES if variant.get(k) is not None}
        extra = dict(**({"switches": switches} if switches else {}), **({"adaptive_share": share} if share else {}))
        wanted, _ = tool.resolve(params)
        wanted = {k: wanted[k] for k in params}
        if not extra and _equivalent(tool, wanted, experiments, name):
            notes.append(dict(info, params=params, why=f"plan already has an equivalent {name}"))
            continue
        made = tool.plans(ctx, **params)
        if not made:
            notes.append(dict(info, params=params, **extra, why="tool not applicable"))
            continue
        plan = apply_switches(made[0], switches)
        if share:
            plan.params["adaptive_share"] = dict(share)
        added.append((label, plan))
        notes.append(dict(info, added=True, params=params, **extra, why="new rows below the share limit"))
    return added, notes


def holdout_mask(train, fraction: float, min_rows: int) -> np.ndarray | None:
    """Deterministic holdout among the new training rows (every k-th by content order); None if too few."""
    new = np.flatnonzero(np.asarray(train.new, bool))
    count = int(round(len(new) * fraction))
    if count < 1 or len(new) - count < 1 or len(new) < min_rows:
        return None
    from .arrivals import fingerprints
    order = new[np.argsort(fingerprints(B.subset(train, np.asarray(train.new, bool))), kind="stable")]
    step = len(order) / count
    picked = order[(np.arange(count) * step).astype(int)]
    mask = np.zeros(len(train.ids), dtype=bool)
    mask[picked] = True
    return mask


def holdout_idle(new_validation_rows: int, th: dict) -> bool:
    """Threshold holdout_needs_new (default off): True when the training holdout would go unused by the decision.

    The holdout readings enter the decision only together with new validation rows (the blended new-row term of
    rsi.strategy.decide, the spec 5.3 weak support, fresh_ties) or through the weak-evidence shrinkage
    (rsi.strategy.shrink, threshold weak_shrink). Without new validation rows and with the shrinkage off, the
    second training of every candidate only fills record fields, so it is left out."""
    if not th.get("holdout_needs_new", False) or new_validation_rows > 0:
        return False
    return not th.get("weak_shrink", True)


def _restrict(plan, keep: np.ndarray):
    """The plan applied to the rows in keep (row-aligned arrays are cut accordingly)."""
    changes = {}
    if plan.sample_weight is not None:
        changes["sample_weight"] = np.asarray(plan.sample_weight)[keep]
    return replace(plan, **changes) if changes else plan


REFRESH_OP = {"op": "view_heads", "keep": True}


def refresh_plan(plan, parent, task, th: dict):
    """Threshold refresh_heads (default off): a classification plan whose parent carries view heads and whose own
    post list has no view_heads gets ``{"op": "view_heads", "keep": true}`` appended, so the candidate's heads are
    the parent's setting refitted on the candidate's training rows (rsi.core.addon_view) instead of the parent's
    arrays, which were fitted on the rows of an earlier round. Appended last: interpolate and the other post
    operations work on the network with the parent's arrays, and the refit follows. Returns the plan unchanged
    when a condition fails. Threshold view_heads_op (a dict, default none) is merged into the view_heads
    operations a plan brings itself (for instance {"forward": "unseen"}, rsi.core.addon_view) and into the
    appended refit (keep stays true there; the refit reads only the keys that act on a fit, such as absent_shift
    and prior_power). Threshold refresh_weight (default 0: off) adds ``head_new_weight`` to both, so the heads weigh
    the latest stage's training rows by that multiple (ws_rsi11_a.md)."""
    post = list(getattr(plan, "post", None) or [])
    own = [i for i, op in enumerate(post) if isinstance(op, dict) and op.get("op") == "view_heads"]
    extra = th.get("view_heads_op") or {}
    if th.get("refresh_weight"):
        extra = dict(extra, head_new_weight=float(th["refresh_weight"]))
    if own and extra:
        # Threshold view_heads_op (default none): keys added to the plan's own view_heads operations.
        return replace(plan, post=[dict(op, **extra) if i in own else op for i, op in enumerate(post)])
    if own or not th.get("refresh_heads", False) or getattr(task, "kind", None) != "classification":
        return plan
    ext = getattr(parent, "extension", None)
    if ext is None or not (ext.get("spec") or {}).get("view"):
        return plan
    return replace(plan, post=post + [dict(extra, **REFRESH_OP)])


def _refreshed(plan, refreshed) -> bool:
    """Did refresh_plan append its view heads refit? (The appended operation carries the view_heads_op keys, so it is
    recognised by op and keep, not by equality with REFRESH_OP.)"""
    before, after = list(getattr(plan, "post", None) or []), list(getattr(refreshed, "post", None) or [])
    if refreshed is plan or len(after) <= len(before):
        return False
    last = after[-1]
    return isinstance(last, dict) and last.get("op") == REFRESH_OP["op"] and last.get("keep") is True


def check_state(state, parent) -> list[str]:
    """Automatic compliance and numeric checks of a trained state; empty when it passes."""
    problems = []
    meta = state.meta or {}
    arrays = list(state.trunk.values()) + list(state.adam_first.values()) + list(state.adam_second.values()) + [state.mean, state.scale]
    if any(not np.all(np.isfinite(np.asarray(a, dtype=float))) for a in arrays):
        problems.append("non-finite parameters")
    hidden = meta.get("hidden")
    if not isinstance(hidden, int) or not 1 <= hidden <= 128:
        problems.append("hidden outside 1..128")
    count = meta.get("parameter_count")
    extra = 0
    if state.extension:
        from rsi.core.checkpoint import extension_parameter_count
        extra = int(extension_parameter_count(state.extension))
    if not isinstance(count, int) or not 0 < count + extra < 100000:
        problems.append("parameter count outside 1..99,999")
    if not isinstance(meta.get("steps"), int) or meta["steps"] <= int(parent.meta.get("steps", 0)):
        problems.append("cumulative steps did not increase")
    if not np.array_equal(np.asarray(state.mean), np.asarray(parent.mean)) or not np.array_equal(np.asarray(state.scale), np.asarray(parent.scale)):
        problems.append("trunk standardization changed")
    return problems


def holdout_fields(model, hold_data, task) -> dict:
    """Holdout error (error rate or RMSE), primary metric and row count of a model on the holdout rows."""
    result = B.evaluate(model, hold_data, task)
    return {"holdout": B.error_of(result, task), "holdout_metric": B.metric_of(result),
            "holdout_rows": len(hold_data.ids)}


def measure(model, val, task, hold=None, probe=None, candidate=True) -> dict:
    """Metrics on all, new and old validation rows (plus the holdout rows when given).

    With ``probe`` (rsi.strategy.objects.probe: the validation objects without a training row) the entry also
    carries ``object_loss``, the primary metric per probe object in its loss form. A model whose outputs are not
    finite on some validation rows (probe rows are among them) carries ``nonfinite_rows``; a candidate
    (``candidate``, every caller but the parent's measurement) is then not qualified: on the platform one such
    sample ends the prediction process."""
    new = np.asarray(val.new, bool)
    res = {"all": B.evaluate(model, val, task), "new": B.evaluate(model, val, task, new),
           "old": B.evaluate(model, val, task, ~new)}
    out = {"metrics": {k: B.compact(v) for k, v in res.items()},
           "error": {k: B.error_of(v, task) for k, v in res.items()},
           "loss": {k: B.loss_of(v, task) for k, v in res.items()},
           "per_row_new": B.per_row(res["new"])}
    if task.kind == "classification" and res["new"]:
        out["new_accuracy"] = B.compact(res["new"]).get("accuracy") if B.compact(res["new"]) else None
    ext = getattr(model, "extension", None)
    tree_spec = (ext or {}).get("spec", {}).get("tree") or {}
    if tree_spec.get("support_limit") is not None and np.any(new):
        from rsi.core.addon_tree import _regime
        from rsi.core.tree_support import anchor_weight
        rows = val.x[new]
        fixed = ext["fixed"]
        weights = anchor_weight(fixed, tree_spec, rows, _regime(fixed, tree_spec, rows))
        out["new_row_support"] = {"rows": len(rows), "affected": int(np.count_nonzero(weights)),
                                  "mean_anchor_weight": round(float(weights.mean()), 6)}
    if probe and probe.get("objects"):
        from .objects import object_losses
        out["object_loss"] = object_losses(model, val, task, probe, res["all"])
        if task.kind == "regression" and res["all"].get("signed_error") is not None:
            out["signed_all"] = np.asarray(res["all"]["signed_error"], dtype=np.float64)   # per-row, not recorded
    bad = int((res["all"] or {}).get("nonfinite_rows") or 0)
    if bad:
        out["nonfinite_rows"] = bad
        if candidate:
            out["qualified"] = False
    return out


def output_checks(entry: dict) -> list[str]:
    """The check that a candidate's outputs are finite on every validation row (``measure``)."""
    bad = entry.get("nonfinite_rows")
    return [f"non-finite outputs on {bad} validation rows"] if bad else []


def add_forward(entry: dict, parent_entry: dict, task, probe) -> None:
    """Set ``entry["forward"]``: the candidate/parent loss ratio over the probe objects (None without a probe)."""
    if not probe or not probe.get("objects") or not entry.get("object_loss") or not parent_entry.get("object_loss"):
        return
    from .objects import forward_ratio
    entry["forward"] = forward_ratio(entry["object_loss"], parent_entry["object_loss"], task, probe.get("rows"))


def race(parent, train, val, task, plans: list, budget_s: float, *, holdout: bool | None = None,
         thresholds=None, clock=time.perf_counter, focus=None) -> list[dict]:
    """Train each plan from the parent and measure it. The first entry is the parent itself.

    ``focus`` holds the rule-added new-focus plans (by identity): one plan, or a list of (label, plan) pairs.
    They are never skipped for the compute budget and are recorded with source "new_focus" and their label;
    a labelled plan's entry is named ``tool[label]``. With threshold own_adam_steps every plan is trained (and
    holdout-retrained) with ``own_adam_steps=True``; with threshold refresh_heads a classification plan without
    view_heads also refits the parent's view heads (``refresh_plan``, entry flag ``heads_refresh``); the given
    plan objects are left unchanged."""
    th = thresholds or B.thresholds()
    started = clock()
    own_steps = bool(th.get("own_adam_steps", False))  # threshold own_adam_steps: every trained plan gets it
    plans = list(plans)
    if focus is None:
        focus = []
    elif not isinstance(focus, (list, tuple)):
        focus = [(None, focus)]
    labels = {id(p): label for label, p in focus}
    rank = {id(p): i for i, (_, p) in enumerate(focus)}
    if not any(p.tool == "plain" for p in plans):
        plans.insert(0, plain_plan())
    # Plain first, then the rule-added new-focus plans in their order, then the rest in the given order.
    plans.sort(key=lambda p: (p.tool != "plain", rank.get(id(p), len(rank))))
    hold = None
    if holdout is None:
        new_val = int(np.asarray(val.new, bool).sum())
        # Threshold race_holdout (default true): false drops the training holdout in every round, which changes the
        # decision under weak and medium evidence (an option of the resource study, not a cut without effect).
        holdout = (bool(th.get("race_holdout", True)) and new_val < th["evidence_strong"]
                   and not holdout_idle(new_val, th))
    if holdout:
        hold = holdout_mask(train, th["holdout_fraction"], th["holdout_min_rows"])
    hold_data = B.subset(train, hold) if hold is not None else None
    fit_data = B.subset(train, ~hold) if hold is not None else None
    # Threshold forward_probe: validation objects without a training row, measured object by object.
    probe = None
    if th.get("forward_probe", False):
        from .objects import probe as find_probe
        probe = find_probe(train, val)

    parent_entry = {"name": "parent", "kind": "parent", "tool": None, "ok": True, "qualified": True,
                    "checks": [], "seconds": 0.0, **measure(parent, val, task, probe=probe, candidate=False)}
    if probe is not None:
        parent_entry["probe"] = {"status": probe["status"], "objects": len(probe["objects"]),
                                 "rows": int(np.asarray(probe["mask"]).sum())}
        parent_entry["probe_info"] = probe
    if hold_data is not None:
        parent_entry.update(holdout_fields(parent, hold_data, task))
        parent_entry["hold_data"] = hold_data
    results = [parent_entry]
    used, durations = set(), []
    for plan in plans:
        is_focus = id(plan) in rank
        label = labels.get(id(plan))
        if own_steps and not plan.own_adam_steps:
            plan = replace(plan, own_adam_steps=True)
        if th.get("tree_support_guard") and any(op.get("op") == "tree_residual" for op in plan.post):
            plan = replace(plan, post=[dict(op, support_guard=True) if op.get("op") == "tree_residual" else op
                                       for op in plan.post])
        refreshed = refresh_plan(plan, parent, task, th)
        name = plan.tool if label is None else f"{plan.tool}[{label}]"
        while name in used:
            name = name + "+"
        used.add(name)
        entry = {"name": name, "kind": "train", "tool": plan.tool, "params": plan.params, "plan": refreshed,
                 **({"source": "new_focus"} if is_focus else {}), **({"label": label} if label is not None else {}),
                 **({"heads_refresh": True} if _refreshed(plan, refreshed) else {}),
                 "ok": False, "qualified": False, "checks": [], "seconds": 0.0, "error_text": None}
        elapsed = clock() - started
        estimate = (sum(durations) / len(durations)) if durations else 0.0
        if durations and elapsed + estimate > budget_s and not is_focus:
            entry["error_text"] = "skipped: compute budget"
            results.append(entry)
            continue
        t0 = clock()
        try:
            trained = B.core().train(parent, train, refreshed, val=val, budget_s=max(1.0, budget_s - elapsed))
            entry["trained"] = trained
            entry.update(measure(trained.state, val, task, probe=probe))
            add_forward(entry, parent_entry, task, probe)
            entry["checks"] = check_state(trained.state, parent) + output_checks(entry)
            if hold_data is not None:
                sub = B.core().train(parent, fit_data, _restrict(refreshed, ~hold), val=val,
                                     budget_s=max(1.0, budget_s - (clock() - started)))
                entry.update(holdout_fields(sub.state, hold_data, task))
                entry["holdout_trained"] = sub
            entry["ok"] = True
            losses = [entry["loss"][k] for k in ("all",)]
            entry["qualified"] = not entry["checks"] and all(B.finite(v) for v in losses)
            if not entry["qualified"] and not entry["checks"]:
                entry["checks"] = ["non-finite validation metric"]
        except Exception as exc:  # a failing tool never stops the round
            entry["error_text"] = f"{type(exc).__name__}: {exc}"[:300]
        entry["seconds"] = round(clock() - t0, 3)
        durations.append(entry["seconds"])
        results.append(entry)
    return results


def history_entry(name: str, artifact_id: str, model, val, task, hold_data=None, parent_entry=None) -> dict:
    """A restored earlier artifact as a race entry (re-evaluated on the current validation rows).

    With the race's holdout rows (new training rows of the current stage, which an earlier stage's artifact never
    trained on) the artifact is measured there directly, so it gets a real holdout term."""
    entry = {"name": name, "kind": "history", "tool": None, "artifact_id": artifact_id, "ok": True,
             "qualified": True, "checks": [], "seconds": 0.0}
    try:
        probe = (parent_entry or {}).get("probe_info")
        entry.update(measure(model, val, task, probe=probe))
        entry["checks"] = list(entry.get("checks") or []) + output_checks(entry)
        if parent_entry is not None:
            add_forward(entry, parent_entry, task, probe)
        if hold_data is not None:
            entry.update(holdout_fields(model, hold_data, task))
        # The same rule as a trained candidate: measure's verdict (non-finite outputs), no failed check, a finite loss.
        entry["qualified"] = (entry.get("qualified") is not False and not entry["checks"]
                              and B.finite(entry["loss"]["all"]))
    except Exception as exc:
        entry.update(ok=False, qualified=False, error_text=f"{type(exc).__name__}: {exc}"[:300])
    return entry


def summary(entry: dict) -> dict:
    """Record-friendly view of a race entry (no arrays or model objects)."""
    keep = {k: entry.get(k) for k in ("name", "kind", "tool", "ok", "qualified", "checks", "seconds", "error_text",
                                      "metrics", "error", "holdout", "holdout_metric", "artifact_id", "source", "label",
                                      "holdout_note", "probe", "heads_refresh", "new_row_support") if entry.get(k) is not None}
    if entry.get("forward"):
        keep["forward"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry["forward"].items()
                           if k != "per_object" or len(entry["forward"]["per_object"]) <= 6}
    if entry.get("params"):
        keep["params"] = {k: v for k, v in entry["params"].items() if isinstance(v, (int, float, str, bool, list, dict))}
    switches = plan_switches(entry.get("plan"))
    if switches:
        keep["switches"] = switches
    return keep


def plan_switches(plan) -> dict:
    """The rsi-4 training switches of a plan that differ from their defaults, plus an interpolate ratio choice
    on the training holdout (records only; empty for a default plan)."""
    if plan is None:
        return {}
    from rsi.core.types import TRAIN_SWITCHES
    out = {k: getattr(plan, k) for k, v in TRAIN_SWITCHES.items() if getattr(plan, k, v) != v}
    if "lr_floor" in out and getattr(plan, "lr_schedule", "constant") == "constant":
        out.pop("lr_floor")
    for item in getattr(plan, "post", None) or []:
        if item.get("op") == "interpolate" and item.get("select"):
            out["interpolate_select"] = item["select"]
    return out
