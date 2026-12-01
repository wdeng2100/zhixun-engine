"""The toolbox: every tool turns a ToolContext plus parameters into TrainPlan objects.

Training itself is done by rsi.core.train. A tool that is not applicable to the
task or data (for example class_balance on a regression task) returns [].
"""
from __future__ import annotations

import numpy as np

from rsi.core.types import BranchSpec

from . import analyzers as az
from .base import BaseTool, ToolContext, P

HOLDOUT_STOP = {"source": "holdout", "fraction": 0.2, "patience": 2}


def _n_classes(ctx: ToolContext) -> int:
    if ctx.task.classes:
        return len(ctx.task.classes)
    return int(ctx.parent.trunk["w2"].shape[1])


def _dims(ctx: ToolContext) -> tuple[int, int]:
    return int(ctx.parent.trunk["w1"].shape[0]), int(ctx.parent.trunk["w2"].shape[1])


class Plain(BaseTool):
    name = "plain"
    summary = "Standard continued training from the parent with the parent's own settings. Always raced as the control."
    params = {}
    symptoms: list[str] = []
    risks = "None; it is the reference every other tool is compared with."

    def _plans(self, ctx, values, clipped):
        return [self.make_plan(ctx, values, clipped)]


class NewWeight(BaseTool):
    name = "new_weight"
    summary = "Upweight rows that newly arrived this stage so a small amount of new data is not drowned by old data."
    params = {"new_weight": P("float", [1.0, 30.0], 4.0)}
    symptoms = ["new_device", "low_new_share"]
    risks = "Large weights overfit few new rows and can hurt old rows; check the old-row error."

    def _plans(self, ctx, values, clipped):
        w = az.new_weights(ctx.train.new, values["new_weight"])
        return [self.make_plan(ctx, values, clipped, sample_weight=w)]


class ReplayMix(BaseTool):
    name = "replay_mix"
    summary = "Reweight so new rows hold a chosen share of the total training weight and old rows replay the rest."
    params = {"new_fraction": P("float", [0.05, 0.9], 0.5)}
    symptoms = ["low_new_share", "new_device"]
    risks = "High new share forgets old data; low share changes little when new rows are few."

    def _plans(self, ctx, values, clipped):
        w = az.replay_mix_weights(ctx.train.new, values["new_fraction"])
        return [self.make_plan(ctx, values, clipped, sample_weight=w)]


class ClassBalance(BaseTool):
    name = "class_balance"
    summary = "Classification only: class weights (n/(k*count))**power so rare classes count more."
    params = {"power": P("float", [0.0, 1.0], 0.5)}
    symptoms = ["class_imbalance"]
    risks = "Full balancing can lower accuracy on frequent classes and raise false alarms."

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "classification":
            return []
        k = _n_classes(ctx)
        cw = az.balanced_class_weights(ctx.train.y, k, values["power"])
        return [self.make_plan(ctx, values, clipped, class_weight=cw)]


class Recency(BaseTool):
    name = "recency"
    summary = "Weight rows by decay**(age in arrival stages) so recent stages count more."
    params = {"decay": P("float", [0.3, 1.0], 0.7)}
    symptoms = ["temporal_drift", "new_device"]
    risks = "Strong decay discards old knowledge; useless if all rows share one stage."

    def _plans(self, ctx, values, clipped):
        w = az.recency_weights(ctx.train.group, values["decay"])
        return [self.make_plan(ctx, values, clipped, sample_weight=w)]


class L2SP(BaseTool):
    name = "l2sp"
    summary = "Train with a pull of the trunk weights toward the parent weights (L2-SP) to limit forgetting."
    params = {"strength": P("float", [1e-4, 10.0], 0.01)}
    symptoms = ["new_device", "low_new_share"]
    risks = "Too strong keeps the parent unchanged; too weak equals plain training."

    def _plans(self, ctx, values, clipped):
        return [self.make_plan(ctx, values, clipped, l2sp=float(values["strength"]))]


class Freeze(BaseTool):
    name = "freeze"
    summary = "Freeze part of the trunk and train the rest. mode: input_layer (w1,b1) or output_layer (w2,b2)."
    params = {"mode": P("str", ["input_layer", "output_layer"], "input_layer")}
    symptoms = ["new_device", "low_new_share"]
    risks = "Frozen layers cannot adapt; gains are limited when the shift needs new features."

    _MODES = {"input_layer": ("w1", "b1"), "output_layer": ("w2", "b2")}

    def _plans(self, ctx, values, clipped):
        return [self.make_plan(ctx, values, clipped, freeze=self._MODES[values["mode"]])]


class Interpolate(BaseTool):
    name = "interpolate"
    summary = "Train, then blend parent and trained weights; ratio alpha is picked on validation or a training holdout."
    params = {"alphas": P("list_float", [0.0, 1.0], [0.25, 0.5, 0.75, 1.0], max_len=6),
              "select": P("str", ["validation", "holdout"], "validation")}
    symptoms: list[str] = []
    risks = "A picked alpha is noisy when the selection rows are few; the holdout choice costs a second training run."

    def _plans(self, ctx, values, clipped):
        post = [{"op": "interpolate", "alphas": [float(a) for a in values["alphas"]]}]
        if values["select"] == "holdout":
            # ratio chosen inside core training on held-out training rows (child refit on the rest)
            post[0]["select"] = "holdout"
        return [self.make_plan(ctx, values, clipped, post=post)]


class Soup(BaseTool):
    name = "soup"
    summary = "Train several seeds from the parent and average their weights (model soup) for a steadier model."
    params = {"members": P("int", [2, 5], 3)}
    symptoms: list[str] = []
    risks = "Costs members times the compute; averaging can blur sharp gains from one seed."

    def _plans(self, ctx, values, clipped):
        return [self.make_plan(ctx, values, clipped, members=int(values["members"]))]


class SolveOutput(BaseTool):
    name = "solve_output"
    summary = "Train briefly, then re-solve the output layer in closed form (ridge) on training rows."
    params = {"ridge": P("float", [1e-6, 10.0], 1e-3), "epochs": P("int", [1, 10], 1)}
    symptoms = ["new_device"]
    risks = "Fits training rows exactly when ridge is tiny; keep ridge moderate."

    def _plans(self, ctx, values, clipped):
        post = [{"op": "solve_output", "ridge": float(values["ridge"])}]
        return [self.make_plan(ctx, values, clipped, post=post)]


class _BranchBase(BaseTool):
    """Shared plan construction for the zero-initialised residual branch tools."""

    def _branch_plan(self, ctx, values, clipped, spec_kwargs: dict, extra_params: dict | None = None):
        d_in, d_out = _dims(ctx)
        continuing = az.has_branch(ctx.parent)
        if continuing:
            # the core keeps the existing branch and ignores the new spec
            cap = max(1, int(ctx.parent.extension["spec"]["branch"].get("hidden", 1)))
            values["hidden"] = cap
        else:
            cap = az.max_branch_hidden(ctx.parent, d_in, d_out)
            if cap < 1:
                return []
            self.clip_extra(values, clipped, "hidden", 1, cap)
        spec = BranchSpec(hidden=int(values["hidden"]), weight_decay=float(values["weight_decay"]),
                          novelty_gate=bool(values.get("novelty_gate", False)),
                          seed=int(values["seed"]), **spec_kwargs)
        sw = az.new_weights(ctx.train.new, values["new_weight"]) if ctx.train.new.any() else None
        plan = self.make_plan(ctx, values, clipped, branch=spec, sample_weight=sw,
                              l2sp=float(values["l2sp"]), early_stop=dict(HOLDOUT_STOP))
        if extra_params:
            plan.params.update(extra_params)
        plan.params["continue_branch"] = continuing
        return [plan]


_BRANCH_PARAMS = {
    "hidden": P("int", [1, 64], 8),
    "weight_decay": P("float", [0.0, 0.1], 1e-3),
    "novelty_gate": P("bool", [False, True], False),
    "new_weight": P("float", [1.0, 20.0], 3.0),
    "l2sp": P("float", [0.0, 1.0], 1e-3),
}


class Branch(_BranchBase):
    name = "branch"
    summary = "Add a zero-initialised residual branch (output starts equal to parent); if the parent has one, keep training it."
    params = dict(_BRANCH_PARAMS)
    symptoms = ["new_device", "capacity_limited"]
    risks = "Extra parameters can overfit few new rows; held-out early stopping and weight decay are applied."

    def _plans(self, ctx, values, clipped):
        return self._branch_plan(ctx, values, clipped, {})


class ConfusionPair(BaseTool):
    name = "confusion_pair"
    summary = "Classification only: find the class pair the parent mixes up most and upweight both classes in the official net."
    params = {"boost": P("float", [1.0, 6.0], 2.0),
              "hard_boost": P("float", [1.0, 6.0], 1.5),
              "pair_rank": P("int", [0, 5], 0)}
    symptoms = ["confusion_pair"]
    risks = "Other classes can lose accuracy; skip when errors are spread over many pairs."

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "classification":
            return []
        info = az.most_confusable_pair(ctx.parent, ctx.train, ctx.task, ctx.predict_fn, rank=values["pair_rank"])
        if info is None:
            return []
        i, j = info["pair"]
        k = _n_classes(ctx)
        counts = az.class_counts(ctx.train.y, k)
        cw = np.ones(k)
        cw[[i, j]] = values["boost"]
        mean_w = float((cw * counts).sum() / max(counts.sum(), 1.0))
        cw = cw / mean_w
        y = np.asarray(ctx.train.y, dtype=np.int64)
        pred = az.parent_predictions(ctx.parent, ctx.train.x, "classification", ctx.predict_fn)
        hard = ((y == i) & (pred == j)) | ((y == j) & (pred == i))
        sw = az.normalize_weights(np.where(hard, values["hard_boost"], 1.0))
        plan = self.make_plan(ctx, values, clipped, class_weight=cw, sample_weight=sw)
        names = ctx.task.classes
        plan.params.update({"pair": [int(i), int(j)], "pair_errors": int(info["errors"]),
                            "pair_share": float(info["share"]),
                            "pair_names": [names[i], names[j]] if names else []})
        return [plan]


class DerivedBranch(_BranchBase):
    name = "derived_branch"
    summary = "Residual branch with arcsinh inputs for skewed columns; if the parent has a branch, keep training it."
    params = {**_BRANCH_PARAMS,
              "skew_threshold": P("float", [0.5, 10.0], 2.0),
              "orders": P("float", [0.5, 4.0], 1.5)}
    symptoms = ["skewed_features"]
    risks = "Gains vanish when the skewed columns are not informative; skipped if no skewed column exists."

    def _plans(self, ctx, values, clipped):
        cols = az.skewed_features(ctx.train.x, values["skew_threshold"], values["orders"])
        if not cols and not az.has_branch(ctx.parent):
            return []
        idx = [int(c["column"]) for c in cols]
        extra = {"skewed_columns": idx}
        return self._branch_plan(ctx, values, clipped,
                                 {"derived": ["arcsinh"], "derived_columns": idx or None}, extra)


class RegimeBranch(_BranchBase):
    name = "regime_branch"
    summary = "Residual branch with one-hot regime groups from columns with few levels; if parent has a branch, keep training it."
    params = {**_BRANCH_PARAMS, "max_levels": P("int", [2, 12], 8)}
    symptoms = ["regime_columns"]
    risks = "Skipped when no regime column is found; many levels with few rows overfit."

    def _plans(self, ctx, values, clipped):
        # Threshold regime_rule reaches the tool through the check-up report ("legacy" when absent).
        rule = (ctx.report or {}).get("regime_rule", "legacy")
        cols = az.regime_columns(ctx.train.x, max_levels=values["max_levels"], rule=rule)
        if not cols and not az.has_branch(ctx.parent):
            return []
        idx = [int(c["column"]) for c in cols]
        extra = {"regime_columns": idx, "regime_levels": [c["levels"] for c in cols]}
        spec = {"regime_columns": idx or None}
        if rule == "unified":
            # Regimes are the occupied joint level cells of these columns (core fit_regime_cells).
            spec["regime_cells"] = True
            extra.update(regime_rule="unified", regime_count=int(cols[0]["n_regimes"]) if cols else 0)
        return self._branch_plan(ctx, values, clipped, spec, extra)


class Calibrate(BaseTool):
    name = "calibrate"
    summary = "Regression only: monotone output calibration to remove a residual trend; continues an existing one."
    params = {"epochs": P("int", [1, 15], 3)}
    symptoms = ["monotone_residual"]
    risks = "A monotone map cannot fix non-monotone errors; fitted on training rows only."

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "regression" or az.has_addon(ctx.parent, "tree"):
            return []          # the monotone map is not defined on top of residual trees
        plan = self.make_plan(ctx, values, clipped, calibration="monotone")
        plan.params["continue_calibration"] = az.has_calibration(ctx.parent)
        return [plan]


class AsymmetricLoss(BaseTool):
    name = "asymmetric_loss"
    summary = "Regression only: penalise over- and under-estimation differently (over/under multipliers)."
    params = {"over": P("float", [0.5, 5.0], 1.3), "under": P("float", [0.5, 5.0], 1.0)}
    symptoms = ["one_sided_error"]
    risks = "Biases predictions on purpose; plain RMSE-like metrics may worsen."

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "regression":
            return []
        loss = {"kind": "asymmetric", "over": float(values["over"]), "under": float(values["under"])}
        return [self.make_plan(ctx, values, clipped, loss=loss)]


class Widen(BaseTool):
    name = "widen"
    summary = "Add hidden units to the trunk (new outgoing weights are 0, output unchanged) when capacity is short."
    params = {"extra": P("int", [1, 64], 8)}
    symptoms = ["capacity_limited"]
    risks = "Hidden size stays <= 128 and parameters < 100000; more units raise overfit risk."

    def _plans(self, ctx, values, clipped):
        cap = az.max_widen(ctx.parent)
        if cap < 1:
            return []
        self.clip_extra(values, clipped, "extra", 1, cap)
        return [self.make_plan(ctx, values, clipped, widen=int(values["extra"]))]


class ObjectBalance(BaseTool):
    name = "object_balance"
    optional = True      # offered only when threshold extra_tools lists it
    summary = "Weight rows so every object (device/engine/batch from row ids) counts the same."
    params = {"power": P("float", [0.25, 1.0], 1.0), "new_weight": P("float", [1.0, 30.0], 1.0)}
    symptoms = ["object_imbalance"]
    risks = "Small objects are noisier; the pooled metric can get worse while most objects get better."

    def _plans(self, ctx, values, clipped):
        w, info = az.object_weights(ctx.train.ids, values["power"], ctx.train.group)
        if not info.get("structure"):
            return []
        if values["new_weight"] > 1.0 and np.asarray(ctx.train.new, bool).any():
            w = az.normalize_weights(w * az.new_weights(ctx.train.new, values["new_weight"]))
        plan = self.make_plan(ctx, values, clipped, sample_weight=w)
        plan.params.update({"objects": info["objects"], "largest_object_rows": info["largest"]})
        return [plan]


class OutputAffine(BaseTool):
    name = "output_affine"
    optional = True
    summary = "Regression: rescale and shift the output (a*y+b in the output layer), picked on unseen validation objects."
    params = {"balance": P("bool", [False, True], True), "new_weight": P("float", [1.0, 30.0], 1.0),
              "epochs": P("int", [1, 30], 5)}
    symptoms = ["unseen_gap", "object_imbalance"]
    risks = "A pair picked on few validation objects can fail on a different kind of object; long-lived objects pay for a shrink."

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "regression" or az.has_calibration(ctx.parent):
            return []
        w = None
        if values["balance"]:
            w, info = az.object_weights(ctx.train.ids, 1.0, ctx.train.group)
            w = w if info.get("structure") else None
        if values["new_weight"] > 1.0 and np.asarray(ctx.train.new, bool).any():
            base = np.ones(len(ctx.train.ids)) if w is None else w
            w = az.normalize_weights(base * az.new_weights(ctx.train.new, values["new_weight"]))
        op = {"op": "output_affine"}
        need = affine_keep_gain(ctx)
        if need is not None:
            op["parent_gain"] = need
        return [self.make_plan(ctx, values, clipped, sample_weight=w, post=[op])]


AFFINE_ARRIVAL_EVIDENCE = ("weak",)


def affine_keep_gain(ctx: ToolContext, th: dict | None = None) -> float | None:
    """Threshold affine_keep_gain (default 0 = off): in a round with new validation rows whose evidence level is in
    affine_arrival_evidence (default ["weak"]), the output_affine pick must beat the parent on the probe objects by
    this fraction, else the trained output (with the parent's own folded pair) stays (rsi.core.postops). The first
    stage (no new validation rows) is left as it is. Returns the required gain, or None when the rule is off here."""
    if th is None:
        from rsi.strategy import backend
        th = backend.thresholds()
    need = float(th.get("affine_keep_gain", 0.0) or 0.0)
    if need <= 0 or not np.asarray(ctx.val.new, bool).any():
        return None
    evidence = (ctx.report or {}).get("evidence")
    return need if evidence in tuple(th.get("affine_arrival_evidence", AFFINE_ARRIVAL_EVIDENCE)) else None


ALL_TOOLS = [Plain, NewWeight, ReplayMix, ClassBalance, Recency, L2SP, Freeze, Interpolate, Soup,
             SolveOutput, Branch, ConfusionPair, DerivedBranch, RegimeBranch, Calibrate,
             AsymmetricLoss, Widen, ObjectBalance, OutputAffine]
