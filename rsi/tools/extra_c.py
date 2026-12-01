"""Optional regression tools: zero-start boosted residual trees on top of the continued network, and the output
shift by the mean error on newly arrived objects (both in rsi.core.addon_tree)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import analyzers as az
from .base import BaseTool, P


class BoostResidual(BaseTool):
    name = "boost_residual"
    optional = True
    summary = "Regression: continue the net, then boosted trees (zero at start) fit its residual; refit or extend."
    params = {"epochs": P("int", [1, 30], 6), "lr_scale": P("float", [0.1, 3.0], 0.4),
              "mode": P("str", ["refit", "extend"], "refit"), "rounds": P("int", [0, 600], 200),
              "blend": P("float", [0.0, 1.0], 0.75), "new_weight": P("float", [1.0, 30.0], 1.0),
              "clip": P("float", [0.0, 500.0], 0.0), "up_share": P("float", [0.0, 1.0], 0.12)}
    symptoms = ["capacity_limited", "regime_columns", "unseen_objects"]
    risks = ("Trees can overestimate badly on an object unlike the training ones; the clip bounds the correction. "
             "CPU grows with rounds and rows.")

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "regression" or az.has_calibration(ctx.parent):
            return []
        w = None
        if values["new_weight"] > 1.0 and np.asarray(ctx.train.new, bool).any():
            w = az.new_weights(ctx.train.new, values["new_weight"])
        op = {"op": "tree_residual", "mode": values["mode"], "rounds": int(values["rounds"]),
              "blend": float(values["blend"])}
        if values["clip"] > 0:
            op["clip"] = float(values["clip"])
        # Upper bound of the total prediction above the anchor model, as a share of the training label spread
        # (0.12 of it: about 10 cycles for the engine task), so the bound carries over to other target units.
        # up_share 0 removes this bound (the regime quantile cap of the post operation stays).
        scale = float(ctx.parent.meta.get("target_scale") or 0.0)
        if values["up_share"] > 0 and scale > 0:
            op["up"] = round(values["up_share"] * scale, 6)
        elif values["up_share"] <= 0:
            op["up"] = None
        if values["mode"] == "extend":
            op["rounds"] = min(op["rounds"], 60)
        return [self.make_plan(ctx, values, clipped, sample_weight=w, post=[op])]



SHIFT_FREEZE = ("w1", "b1", "w2", "branch", "calib")   # only the output bias trains, at a negligible rate
SHIFT_LR_FACTOR = 1e-3
# Reviewed limits, the same for rule and model candidates (values beyond them are cut and recorded in "clipped");
# defined once in rsi.core.addon_tree, where the output_shift operation applies them to every plan.
from rsi.core.addon_tree import (SHIFT_MAX_CAP_SHARE, SHIFT_MAX_TOTAL_CAP, SHIFT_MIN_OBJECTS,  # noqa: E402
                                 SHIFT_REGIME_KEY)


def shift_limits(values: dict, clipped: dict, th: dict | None = None) -> None:
    """Hold the parameters of new_shift / new_shift_half inside the reviewed limits (in place)."""
    BaseTool.clip_extra(values, clipped, "total_cap", 0.0, SHIFT_MAX_TOTAL_CAP)
    BaseTool.clip_extra(values, clipped, "cap_share", 0.0, SHIFT_MAX_CAP_SHARE)
    BaseTool.clip_extra(values, clipped, "min_objects", SHIFT_MIN_OBJECTS, 1000)
    if values.get("by") == "regime":
        if th is None:
            from rsi.strategy import backend
            th = backend.thresholds()
        if not th.get(SHIFT_REGIME_KEY, False):
            prev = clipped.get("by", {}).get("given", "regime")
            clipped["by"] = {"given": prev, "used": "pooled"}
            values["by"] = "pooled"


def arrived_objects(ctx) -> int:
    """Distinct objects among the training rows that arrived after the first stage (Dataset.group > 0)."""
    from rsi.core.addon_tree import object_key
    group = np.asarray(ctx.train.group)
    return len({object_key(ctx.train.ids[i]) for i in np.flatnonzero(group > 0)})


class NewShift(BaseTool):
    name = "new_shift"
    optional = True
    summary = ("Regression, arrival rounds: shift the output by -step x the parent's mean error on the training rows "
               "of the objects that arrived so far (rows weighted, needs min_objects objects).")
    params = {"step": P("float", [0.0, 1.0], 1.0), "min_objects": P("int", [2, 1000], 10),
              "cap_share": P("float", [0.0, 1.0], 0.1), "total_cap": P("float", [0.0, 1.0], 0.03),
              "by": P("str", ["pooled", "regime"], "pooled"), "min_rows": P("int", [1, 100000], 100)}
    symptoms = ["unseen_objects", "one_sided_error"]
    risks = ("Assumes the new objects as a group are offset the same way; objects offset the other way get worse. "
             "The probe objects keep the shift small.")

    thresholds: dict | None = None    # tests may pin the thresholds read by shift_limits

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "regression" or not np.asarray(ctx.train.new, bool).any():
            return []
        ext = ctx.parent.extension
        if ext is None or not ext["spec"].get("tree"):
            # Only for parents with the residual-tree extension: the shift is then added after the tree bounds.
            # On a parent without it the shift would be folded into b2 (platform trial 7: B, round 5, a regression).
            return []
        shift_limits(values, clipped, self.thresholds)
        if arrived_objects(ctx) < int(values["min_objects"]):
            return []
        op = {"op": "output_shift", "step": float(values["step"]), "min_objects": int(values["min_objects"]),
              "cap_share": float(values["cap_share"]), "total_cap": float(values["total_cap"])}
        if values["by"] == "regime":      # per-regime estimate; the pooled op dict stays as it was
            op.update(by="regime", min_rows=int(values["min_rows"]))
        from rsi.core.addon_tree import planned_shift
        planned = planned_shift(ctx.parent, ctx.train, op)
        if planned is None or abs(planned["delta"]) < 1e-6:
            return []          # nothing to shift: the cumulative shift is at its limit in the needed direction
        plan = self.make_plan(ctx, values, clipped, freeze=SHIFT_FREEZE, post=[op])
        base = float(ctx.parent.meta.get("learning_rate") or 0.0)
        return [replace(plan, epochs=1, learning_rate=base * SHIFT_LR_FACTOR if base > 0 else None)]


class NewShiftHalf(NewShift):
    name = "new_shift_half"
    summary = "Regression, arrival rounds: half of new_shift (step 0.5), raced beside it."
    params = {"step": P("float", [0.0, 1.0], 0.5), "min_objects": P("int", [2, 1000], 10),
              "cap_share": P("float", [0.0, 1.0], 0.1), "total_cap": P("float", [0.0, 1.0], 0.03),
              "by": P("str", ["pooled", "regime"], "pooled"), "min_rows": P("int", [1, 100000], 100)}


SHIFT_TOOLS = ("new_shift", "new_shift_half")
TOOLS = [BoostResidual, NewShift, NewShiftHalf]
