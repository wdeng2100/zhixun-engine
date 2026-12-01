"""PyTorch float64 continuation training that reproduces the official NumPy `Model.fit` step by step.

With every tool switched off (plain plan) each epoch shuffles with
`default_rng(SeedSequence([seed, meta["epochs"]]))`, slices batches of `batch_size`, uses mean softmax
cross-entropy (classification) or mean squared error on `(y - target_mean) / target_scale` (regression),
clips the global gradient norm at 5, and applies Adam (0.9, 0.999, eps 1e-8 after the square root) with
bias correction on the shared `meta["steps"]` counter.

Optional switches (all off by default, see TrainPlan): `own_adam_steps` gives newly created extension
parameter groups their own Adam step counter (extension spec "adam_steps") and bias-corrects newly widened
trunk units on their own count within the creating run; `lr_schedule="cosine"` decays the run learning rate
per step; `weight_average="tail"` returns the running mean of the trainable weights over the last half of
the planned steps; the interpolate post op with `"select": "holdout"` picks its ratio on a training-internal
holdout (child refit on the fit rows), so the validation rows never influence the trained state.
"""
from __future__ import annotations

import copy
import math
import os
import time

import numpy as np
import torch

from . import forward
from .checkpoint import PARAMETERS, clone_state, validate_state
from .data import subset
from .metrics import classification_metrics, metric_value, regression_metrics
from .types import Dataset, ModelState, TrainPlan, Trained
from . import postops
from .weights import add_branch, add_calibration, average, interpolate, solve_output, widen

FREEZABLE = {"w1", "b1", "w2", "b2", "branch", "calib"}
LOSS_KINDS = {"classification": ("default", "focal"), "regression": ("default", "asymmetric")}
_HIGHER = {"macro_f1": True, "accuracy": True, "rmse": False, "mae": False}
INTERPOLATE_HOLDOUT = 0.2   # default share of training rows held out to pick the interpolation ratio
ADAM_GROUPS = {"branch_": "branch", "calib_": "calib"}


def cosine_rate(lr: float, step: int, total: int, floor: float) -> float:
    """Learning rate of run step `step` (0-based) out of `total`: lr at step 0, decaying towards floor * lr."""
    if total <= 1:
        return lr
    low = lr * floor
    return low + (lr - low) * 0.5 * (1.0 + math.cos(math.pi * step / total))


def _group(name: str) -> str | None:
    for prefix, group in ADAM_GROUPS.items():
        if name.startswith(prefix):
            return group
    return None


def _threads() -> int:
    value = int(os.environ.get("RSI_TORCH_THREADS", "1"))
    return min(2, max(1, value))


def _default_metric(kind: str) -> str:
    return "macro_f1" if kind == "classification" else "rmse"


def _check_plan(parent: ModelState, train: Dataset, plan: TrainPlan, val: Dataset | None) -> None:
    kind = parent.meta["task"]
    n = len(train.y)
    if train.x.ndim != 2 or train.x.shape != (n, len(parent.meta["paths"])) or n == 0:
        raise ValueError("training matrix does not match the checkpoint schema")
    if not np.all(np.isfinite(train.x)):
        raise ValueError("training features must be finite")
    if kind == "classification" and (np.any(train.y < 0) or np.any(train.y >= len(parent.meta["classes"]))):
        raise ValueError("unknown class index in training rows")
    if type(plan.epochs) is not int or not 1 <= plan.epochs <= 10000:
        raise ValueError("epochs must be between 1 and 10000")
    if plan.learning_rate is not None and not (0 < plan.learning_rate <= 1):
        raise ValueError("learning_rate must be in (0, 1]")
    if plan.batch_size is not None and (type(plan.batch_size) is not int or not 1 <= plan.batch_size <= 65536):
        raise ValueError("batch_size must be an integer in 1..65536")
    if plan.seed is not None and (type(plan.seed) is not int or not 0 <= plan.seed < 2 ** 32):
        raise ValueError("seed must fit an unsigned 32-bit integer")
    if plan.sample_weight is not None:
        w = np.asarray(plan.sample_weight, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"sample_weight has shape {w.shape}; it needs one weight per training row, "
                             f"length len(train.y) = {n}")
        if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("sample_weight must be finite, nonnegative, one per training row")
    if plan.class_weight is not None:
        if kind != "classification":
            raise ValueError("class_weight is only defined for classification")
        c = np.asarray(plan.class_weight, dtype=np.float64)
        k = len(parent.meta["classes"])
        if c.shape != (k,):
            raise ValueError(f"class_weight has shape {c.shape}; it needs one weight per class, "
                             f"length len(parent.meta['classes']) = {k}")
        if not np.all(np.isfinite(c)) or np.any(c < 0):
            raise ValueError("class_weight must be finite and nonnegative, one per class")
    if not (plan.l2sp >= 0 and math.isfinite(plan.l2sp)):
        raise ValueError("l2sp must be a finite nonnegative number")
    if not set(plan.freeze) <= FREEZABLE:
        raise ValueError(f"freeze must be a subset of {sorted(FREEZABLE)}; got {plan.freeze!r:.60}")
    if type(plan.widen) is not int or plan.widen < 0:
        raise ValueError("widen must be a nonnegative integer")
    if plan.calibration not in (None, "monotone"):
        raise ValueError("calibration must be None or 'monotone'")
    if plan.calibration and kind != "regression":
        raise ValueError("monotone calibration is only defined for regression")
    loss = plan.loss or {"kind": "default"}
    allowed = LOSS_KINDS[kind]
    if not isinstance(loss, dict):
        raise ValueError(f"loss must be a dict such as {{'kind': 'default'}} (kinds for {kind}: {', '.join(allowed)}); "
                         f"got {loss!r:.60}")
    if loss.get("kind", "default") not in allowed:
        raise ValueError(f"loss kind {loss.get('kind')!r} is not allowed for {kind}; allowed: {', '.join(allowed)}")
    if loss.get("kind") == "asymmetric":
        if not all(float(loss.get(k, 1.0)) > 0 for k in ("over", "under")):
            raise ValueError("asymmetric loss weights must be positive")
    if loss.get("kind") == "focal":
        gamma = loss.get("gamma", 2.0)
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not 0 <= float(gamma) <= 5:
            raise ValueError("focal loss gamma must be a number in [0, 5]")
    if plan.early_stop is not None:
        es = plan.early_stop
        if not isinstance(es, dict):
            raise ValueError("early_stop must be None or a dict such as {'source': 'holdout', 'fraction': 0.2, "
                             f"'patience': 2}}; got {es!r:.60}")
        if es.get("source") not in ("holdout", "validation"):
            raise ValueError("early_stop source must be 'holdout' or 'validation'")
        if es["source"] == "validation" and val is None:
            raise ValueError("early_stop on validation needs val")
        if es["source"] == "holdout" and not 0 < float(es.get("fraction", 0.2)) < 1:
            raise ValueError("holdout fraction must be in (0, 1)")
        if type(es.get("patience", 2)) is not int or es.get("patience", 2) < 1:
            raise ValueError("patience must be a positive integer")
    if not isinstance(plan.post, (list, tuple)):
        raise ValueError(f"post must be a list of dicts such as [{{'op': 'interpolate', 'alphas': [0.5, 1.0]}}]; "
                         f"got {plan.post!r:.60}")
    for i, op in enumerate(plan.post):
        if not isinstance(op, dict):
            raise ValueError(f"post[{i}] must be a dict such as {{'op': 'interpolate', 'alphas': [0.5, 1.0]}}; "
                             f"got {op!r:.60}")
        if op.get("op") not in ("interpolate", "solve_output") and postops.known(op.get("op")):
            postops.check(op, parent.meta["task"])     # a registered post operation (rsi.core.postops)
            continue
        if op.get("op") not in ("interpolate", "solve_output"):
            raise ValueError(f"unknown post operation {op.get('op')!r} in post[{i}]; supported: 'interpolate' "
                             "(keys alphas, select, fraction, metric), 'solve_output' (key ridge)")
        if op["op"] == "interpolate" and not all(0 < float(a) <= 1 for a in op.get("alphas", [])):
            raise ValueError("interpolate alphas must be in (0, 1]")
        if op["op"] == "interpolate" and op.get("select", "validation") not in ("validation", "holdout"):
            raise ValueError("interpolate select must be 'validation' or 'holdout'")
        if op["op"] == "interpolate" and not 0 < float(op.get("fraction", INTERPOLATE_HOLDOUT)) < 1:
            raise ValueError("interpolate holdout fraction must be in (0, 1)")
    if type(plan.own_adam_steps) is not bool:
        raise ValueError("own_adam_steps must be a bool")
    if plan.lr_schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    if isinstance(plan.lr_floor, bool) or not isinstance(plan.lr_floor, (int, float)) or not 0 <= plan.lr_floor <= 1:
        raise ValueError("lr_floor must be a number in [0, 1]")
    if plan.weight_average not in ("none", "tail"):
        raise ValueError("weight_average must be 'none' or 'tail'")
    if type(plan.members) is not int or not 1 <= plan.members <= 16:
        raise ValueError("members must be an integer in 1..16")
    if val is not None and (val.x.ndim != 2 or val.x.shape[1] != len(parent.meta["paths"])):
        raise ValueError("validation matrix does not match the checkpoint schema")


def _row_weights(plan: TrainPlan, data_y: np.ndarray, index: np.ndarray, n_total: int) -> np.ndarray:
    weight = np.ones(n_total) if plan.sample_weight is None else np.asarray(plan.sample_weight, dtype=np.float64).copy()
    if plan.class_weight is not None:
        weight = weight * np.asarray(plan.class_weight, dtype=np.float64)[data_y]
    weight = weight[index]
    if weight.sum() <= 0:
        raise ValueError("all training weights are zero")
    # Mean 1 over the fitted rows; all-ones weights stay exactly 1 (official loss).
    return weight / weight.mean() if np.any(weight != 1.0) else weight


def _summary(values: dict) -> dict:
    return {k: v for k, v in values.items() if not isinstance(v, np.ndarray)}


def _metrics(state: ModelState, data: Dataset) -> dict:
    prediction = forward.predict(state, data.x)
    if state.meta["task"] == "classification":
        return _summary(classification_metrics(prediction, data.y))
    return _summary(regression_metrics(prediction, data.y))


def _better(metric: str, a: float, b: float | None) -> bool:
    if b is None:
        return True
    return a > b if _HIGHER.get(metric, True) else a < b


def build_start(parent: ModelState, fit: Dataset, plan: TrainPlan, notes: list) -> ModelState:
    """Apply the output-preserving structure changes of the plan (widen, branch, calibration).

    With `plan.own_adam_steps`, every extension group created here starts its own Adam step counter at 0
    (extension spec "adam_steps"); groups continued from the parent keep whatever counting they had.
    """
    state = clone_state(parent)
    if plan.widen:
        state = widen(state, plan.widen, plan.seed if plan.seed is not None else state.meta["seed"])
    has_branch = state.extension is not None and state.extension["spec"].get("branch")
    if plan.branch is not None:
        if has_branch:
            notes.append({"note": "parent already has a residual branch; it continues training and the new BranchSpec is ignored"})
        else:
            state = add_branch(state, plan.branch, fit)
    has_calibration = state.extension is not None and state.extension["spec"].get("calibration")
    if plan.calibration == "monotone":
        if has_calibration:
            notes.append({"note": "parent already has a monotone calibration; it continues training"})
        else:
            state = add_calibration(state, fit)
    if plan.own_adam_steps and state.extension is not None:
        before = set((parent.extension or {}).get("params", {}))
        created = {_group(n) for n in state.extension["params"] if n not in before} - {None}
        if created:
            steps = dict(state.extension["spec"].get("adam_steps") or {})
            steps.update({g: 0 for g in sorted(created)})
            state.extension["spec"]["adam_steps"] = steps
            notes.append({"note": f"own Adam step counters from 0 for new {', '.join(sorted(created))} parameters"})
    return state


def _tree_offset(state: ModelState, x, z=None) -> np.ndarray:
    """Reuse the cached tree sum, then apply the current parent's bounds, anchor and shift."""
    from . import addon_tree
    ext = state.extension
    base = None
    if addon_tree.bounded(ext["spec"]["tree"]):
        _, base = forward.raw_output(addon_tree._without_trees(state), x, z=z)
    return addon_tree.output(ext, x, base)[:, 0]


class _Network:
    """Torch view of a ModelState for training (inputs precomputed with the NumPy feature pipeline)."""

    def __init__(self, state: ModelState, data: Dataset, plan: TrainPlan):
        self.state = state
        self.kind = state.meta["task"]
        ext = state.extension
        self.branch = bool(ext is not None and ext["spec"].get("branch"))
        self.gate = bool(self.branch and ext["spec"]["branch"].get("novelty_gate"))
        self.calibration = bool(ext is not None and ext["spec"].get("calibration"))
        self.z = torch.from_numpy(forward.trunk_input(state, data.x))
        self.u = torch.from_numpy(forward.branch_features(ext, data.x)) if self.branch else None
        self.d = torch.from_numpy(forward.novelty_distance(ext, data.x)) if self.gate else None
        self.knots = torch.from_numpy(ext["fixed"]["calib_knots"]) if self.calibration else None
        self.weight_decay = float(ext["spec"]["branch"]["weight_decay"]) if self.branch else 0.0
        if self.kind == "regression":
            target = (data.y - state.meta["target_mean"]) / state.meta["target_scale"]
            if ext is not None and ext["spec"].get("tree"):
                # The parent's residual trees stay attached and keep correcting the output, so the network trains
                # toward the target minus their contribution (fixed per row, taken at the start of this run).
                target = target - _tree_offset(state, data.x, self.z.numpy())
            self.target = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float64))
        else:
            self.target = torch.from_numpy(np.asarray(data.y, dtype=np.int64))
        names = list(PARAMETERS) + (sorted(ext["params"]) if ext is not None else [])
        self.names = names
        self.values = {n: torch.from_numpy(self._np(state, n).copy()) for n in names}
        self.first = {n: torch.from_numpy(self._np(state, n, "first").copy()) for n in names}
        self.second = {n: torch.from_numpy(self._np(state, n, "second").copy()) for n in names}
        frozen = set(plan.freeze)
        self.trainable = [n for n in names if n not in frozen and not (n.startswith("branch_") and "branch" in frozen)
                          and not (n.startswith("calib_") and "calib" in frozen)]
        self.anchor = {n: self.values[n].clone() for n in PARAMETERS}

    @staticmethod
    def _np(state, name, group="value"):
        if name in PARAMETERS:
            return {"value": state.trunk, "first": state.adam_first, "second": state.adam_second}[group][name]
        ext = state.extension
        return {"value": ext["params"], "first": ext["adam_first"], "second": ext["adam_second"]}[group][name]

    def output(self, p: dict, idx: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.z[idx] @ p["w1"] + p["b1"])
        out = hidden @ p["w2"] + p["b2"]
        if self.branch:
            g = torch.tanh(self.u[idx] @ p["branch_w1"] + p["branch_b1"]) @ p["branch_w2"] + p["branch_b2"]
            if self.gate:
                gate = 0.5 * (1.0 + torch.tanh(0.5 * torch.exp(p["branch_gate_loga"][0]) * (self.d[idx] - p["branch_gate_c"][0])))
                g = g * gate[:, None]
            out = out + g
        if self.calibration:
            knots = self.knots
            slopes = torch.exp(p["calib_logslope"])
            v0 = knots[0] + p["calib_offset"][0]
            values = torch.cat([v0.reshape(1), v0 + torch.cumsum((knots[1:] - knots[:-1]) * slopes, 0)])
            o = out[:, 0]
            seg = torch.clamp(torch.searchsorted(knots, o.detach().contiguous(), right=True) - 1, 0, len(slopes) - 1)
            out = (values[seg] + slopes[seg] * (o - knots[seg]))[:, None]
        return out

    def snapshot(self, meta: dict, values: dict | None = None, own: dict | None = None,
                 widen: tuple | None = None) -> ModelState:
        """State at this point; `values` overrides parameter values (tail average), `own` the extension step
        counters, `widen` = (masks, own count) converts the new trunk units' moments to the shared counter."""
        state = clone_state(self.state)
        state.meta = copy.deepcopy(meta)
        for n in self.names:
            for group, source in (("value", self.values), ("first", self.first), ("second", self.second)):
                if group == "value" and values is not None and n in values:
                    source = values
                target = self._np(state, n, group)
                target[...] = source[n].detach().numpy()
        if own:
            state.extension["spec"]["adam_steps"] = dict(own)
        if widen is not None and widen[1] > 0:
            # Hand the new units back in the official (shared-counter) format: store moments whose shared
            # bias correction recovers their own-count debiased estimates.
            masks, k = widen
            shared = meta["steps"]
            r1 = (1 - .9 ** shared) / (1 - .9 ** k)
            r2 = (1 - .999 ** shared) / (1 - .999 ** k)
            for n, mask in masks.items():
                m = mask.numpy()
                state.adam_first[n][m] = state.adam_first[n][m] * r1
                state.adam_second[n][m] = state.adam_second[n][m] * r2
        validate_state(state)
        return state


def _train_member(start: ModelState, fit: Dataset, weight: np.ndarray, plan: TrainPlan, seed: int, *,
                  hold: Dataset | None, val: Dataset | None, deadline: float | None, member: int) -> tuple[ModelState, list]:
    meta = copy.deepcopy(start.meta)
    if plan.batch_size is not None:
        meta["batch_size"] = int(plan.batch_size)
    net = _Network(start, fit, plan)
    # A plan learning rate applies to this run only; the child keeps the parent's metadata (base) learning rate,
    # so a tool's lr_scale (a multiple of that base) never compounds over adopted rounds.
    lr = float(plan.learning_rate) if plan.learning_rate is not None else meta["learning_rate"]
    batch_size = meta["batch_size"]
    n = len(fit.y)
    w = torch.from_numpy(np.asarray(weight, dtype=np.float64))
    loss_spec = plan.loss or {"kind": "default"}
    asymmetric = loss_spec.get("kind") == "asymmetric"
    gamma = float(loss_spec.get("gamma", 2.0)) if loss_spec.get("kind") == "focal" else 0.0
    over, under = float(loss_spec.get("over", 1.0)), float(loss_spec.get("under", 1.0))
    trunk_trainable = [k for k in PARAMETERS if k in net.trainable]
    trunk_count = max(1, sum(net.values[k].numel() for k in trunk_trainable))
    decay_names = [k for k in ("branch_w1", "branch_w2") if k in net.trainable]
    params = {k: (v.requires_grad_(True) if k in net.trainable else v) for k, v in net.values.items()}
    es = plan.early_stop
    monitor = None
    if es is not None:
        monitor = {"source": es["source"], "metric": es.get("metric") or _default_metric(meta["task"]),
                   "patience": int(es.get("patience", 2))}
    best, best_score, since = None, None, 0
    history = []
    # Optional switches (each inactive branch leaves the official arithmetic untouched).
    total_steps = plan.epochs * math.ceil(n / batch_size)
    cosine = plan.lr_schedule == "cosine"
    spec_steps = (start.extension or {}).get("spec", {}).get("adam_steps") or {}
    own = {g: int(c) for g, c in spec_steps.items()}
    own_of = {k: _group(k) for k in net.trainable if _group(k) in own}
    own_active = {g for g in own if any(v == g for v in own_of.values())}
    widen_masks, widen_k = {}, 0
    if plan.own_adam_steps and plan.widen:
        old = start.meta["hidden"] - plan.widen
        for name, shape_axis in (("w1", 1), ("b1", 0), ("w2", 0)):
            if name in net.trainable:
                mask = torch.zeros(net.values[name].shape, dtype=torch.bool)
                index = [slice(None)] * mask.ndim
                index[shape_axis] = slice(old, None)
                mask[tuple(index)] = True
                widen_masks[name] = mask
    tail_from = total_steps // 2 if plan.weight_average == "tail" else None
    tail_sum, tail_count, run_step = {}, 0, 0

    def take_snapshot():
        values = None
        if tail_count:
            values = {k: tail_sum[k] / tail_count for k in tail_sum}
        return net.snapshot(meta, values, own if own else None, (widen_masks, widen_k) if widen_masks else None)

    for _ in range(plan.epochs):
        rng = np.random.default_rng(np.random.SeedSequence([seed, meta["epochs"]]))
        order = rng.permutation(n)
        loss_sum = 0.0
        for begin in range(0, n, batch_size):
            idx = torch.from_numpy(order[begin:begin + batch_size])
            out = net.output(params, idx)
            if net.kind == "classification":
                log_p = torch.log_softmax(out, dim=1).gather(1, net.target[idx][:, None])[:, 0]
                per_row = -log_p
                if gamma > 0:
                    # Focal loss: (1 - p_y)^gamma * cross-entropy; gamma == 0 keeps the default loss exactly.
                    per_row = (1.0 - torch.exp(log_p)) ** gamma * per_row
            else:
                error = out[:, 0] - net.target[idx]
                per_row = error ** 2
                if asymmetric:
                    per_row = torch.where(error > 0, over * per_row, under * per_row)
            weighted = (w[idx] * per_row).sum()
            total = weighted / len(idx)
            loss_sum += float(weighted.detach())
            if plan.l2sp > 0:
                total = total + plan.l2sp * sum(((params[k] - net.anchor[k]) ** 2).sum() for k in trunk_trainable) / trunk_count
            if net.weight_decay > 0 and decay_names:
                total = total + net.weight_decay * sum((params[k] ** 2).sum() for k in decay_names)
            grads = torch.autograd.grad(total, [params[k] for k in net.trainable])
            norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
            if not math.isfinite(norm):
                raise ValueError("nonfinite gradient")
            meta["steps"] += 1
            coefficient = min(1.0, 5.0 / max(norm, 1e-12))
            bias1, bias2 = 1 - .9 ** meta["steps"], 1 - .999 ** meta["steps"]
            step_lr = cosine_rate(lr, run_step, total_steps, float(plan.lr_floor)) if cosine else lr
            if own_active:
                for g in own_active:
                    own[g] += 1
            if widen_masks:
                widen_k += 1
                wide1, wide2 = 1 - .9 ** widen_k, 1 - .999 ** widen_k
            with torch.no_grad():
                for name, gradient in zip(net.trainable, grads):
                    gradient = gradient * coefficient
                    net.first[name] = .9 * net.first[name] + .1 * gradient
                    net.second[name] = .999 * net.second[name] + .001 * gradient ** 2
                    if name in own_of:
                        k = own[own_of[name]]
                        first = net.first[name] / (1 - .9 ** k)
                        second = net.second[name] / (1 - .999 ** k)
                    elif name in widen_masks:
                        mask = widen_masks[name]
                        d1, d2 = torch.full_like(net.first[name], bias1), torch.full_like(net.first[name], bias2)
                        d1[mask], d2[mask] = wide1, wide2
                        first = net.first[name] / d1
                        second = net.second[name] / d2
                    else:
                        first = net.first[name] / bias1
                        second = net.second[name] / bias2
                    params[name].sub_(step_lr * first / (torch.sqrt(second) + 1e-8))
                if not all(bool(torch.isfinite(params[k]).all()) for k in net.trainable):
                    raise ValueError("nonfinite model state")
                run_step += 1
                if tail_from is not None and run_step > tail_from:
                    for k in net.trainable:
                        value = params[k].detach()
                        tail_sum[k] = tail_sum[k] + value if k in tail_sum else value.clone()
                    tail_count += 1
        meta["epochs"] += 1
        state = take_snapshot()
        record = {"epoch": meta["epochs"], "step": meta["steps"], "loss": loss_sum / n, "member": member, "seed": seed}
        if plan.learning_rate is not None:
            record["learning_rate"] = lr
        if cosine:
            record["lr_last"] = step_lr
        if tail_count:
            record["tail_average"] = tail_count
        if hold is not None:
            record["holdout"] = _metrics(state, hold)
        if val is not None:
            record["validation"] = _metrics(state, val)
        history.append(record)
        if monitor is not None:
            score = record["holdout" if monitor["source"] == "holdout" else "validation"][monitor["metric"]]
            if _better(monitor["metric"], score, best_score):
                best, best_score, since = state, score, 0
            else:
                since += 1
            if since >= monitor["patience"]:
                record["early_stop"] = True
                break
        else:
            best = state
        if deadline is not None and time.monotonic() > deadline:
            record["budget_stop"] = True
            break
    if monitor is not None:
        history.append({"member": member, "selected_epoch": best.meta["epochs"], "selected_step": best.meta["steps"],
                        "selected_by": monitor["source"], "metric": monitor["metric"], "score": best_score})
    return best, history


def _fit_members(parent: ModelState, fit: Dataset, weight: np.ndarray, plan: TrainPlan, base_seed: int, *,
                 hold: Dataset | None, val: Dataset | None, deadline: float | None, history: list) -> tuple[ModelState, ModelState]:
    """Build the start state on `fit` and train the plan's members; returns (start, trained or averaged)."""
    start = build_start(parent, fit, plan, history)
    members = []
    for member in range(plan.members):
        if member and deadline is not None and time.monotonic() > deadline:
            history.append({"note": f"budget reached; trained {member} of {plan.members} members"})
            break
        state, records = _train_member(start, fit, weight, plan, base_seed + member, hold=hold, val=val,
                                       deadline=deadline, member=member)
        members.append(state)
        history.extend(records)
    state = average(members) if len(members) > 1 else members[0]
    if len(members) > 1:
        history.append({"post": "average", "members": len(members), "step": state.meta["steps"]})
    return start, state


def _pick_alpha(task: str, start: ModelState, state: ModelState, alphas: list, data: Dataset, metric: str):
    scores, chosen, chosen_score, chosen_alpha = {}, None, None, None
    for alpha in alphas:
        candidate = interpolate(start, state, alpha)
        score = metric_value(task, forward.predict(candidate, data.x), data.y, metric)
        scores[str(alpha)] = score
        if _better(metric, score, chosen_score):
            chosen, chosen_score, chosen_alpha = candidate, score, alpha
    return chosen, chosen_alpha, scores


def train(parent: ModelState, train: Dataset, plan: TrainPlan, *, val: Dataset | None = None,
          budget_s: float | None = None) -> Trained:
    """Continue training `parent` on `train` following `plan`.

    Gradients and every fitted statistic (branch normalization, derived features, regime clusters,
    calibration knots, output solve) use `train` rows only; with an early-stop holdout they use the
    non-held-out training rows. `val` is used only for selection (early stopping on validation, the
    interpolation ratio unless the interpolate op selects on the holdout) and for the per-epoch record.
    """
    started = time.monotonic()
    deadline = started + budget_s if budget_s is not None else None
    _check_plan(parent, train, plan, val)
    torch.set_num_threads(_threads())
    n = len(train.y)
    task = parent.meta["task"]
    base_seed = plan.seed if plan.seed is not None else parent.meta["seed"]
    fit_index, hold_index = np.arange(n), None
    if plan.early_stop is not None and plan.early_stop["source"] == "holdout":
        if n < 2:
            raise ValueError("holdout early stopping needs at least two training rows")
        count = min(n - 1, max(1, int(round(float(plan.early_stop.get("fraction", 0.2)) * n))))
        order = np.random.default_rng(np.random.SeedSequence([base_seed, parent.meta["steps"], 1])).permutation(n)
        hold_index, fit_index = np.sort(order[:count]), np.sort(order[count:])
    fit = subset(train, fit_index) if hold_index is not None else train
    hold = subset(train, hold_index) if hold_index is not None else None
    labels = np.asarray(train.y, dtype=np.int64) if task == "classification" else np.zeros(n, dtype=np.int64)
    weight = _row_weights(plan, labels, fit_index, n)
    history: list = []
    switches = {k: getattr(plan, k) for k, v in (("own_adam_steps", False), ("lr_schedule", "constant"),
                                                 ("weight_average", "none")) if getattr(plan, k) != v}
    if switches:
        if plan.lr_schedule == "cosine":
            switches["lr_floor"] = float(plan.lr_floor)
        history.append({"note": "training switches", "switches": switches})
    start, state = _fit_members(parent, fit, weight, plan, base_seed, hold=hold, val=val, deadline=deadline,
                                history=history)
    for position, op in enumerate(plan.post):
        if op["op"] == "solve_output":
            state = solve_output(state, fit, float(op.get("ridge", 1e-3)), weight)
            history.append({"post": "solve_output", "ridge": float(op.get("ridge", 1e-3))})
            continue
        if op["op"] in postops.OPS:
            state, record = postops.run(state, fit, weight, val, op, {"parent": parent, "train": train})
            history.append(record)
            continue
        alphas = [float(a) for a in op.get("alphas", [0.25, 0.5, 0.75, 1.0])]
        metric = op.get("metric") or _default_metric(task)
        if op.get("select", "validation") != "holdout":
            source, data = ("validation", val) if val is not None else (("holdout", hold) if hold is not None else ("train", fit))
            state, chosen_alpha, scores = _pick_alpha(task, start, state, alphas, data, metric)
            history.append({"post": "interpolate", "alpha": chosen_alpha, "selected_by": source, "metric": metric,
                            "scores": scores})
            continue
        alphas = sorted(alphas)  # ties go to the smaller ratio, as in rsi.strategy.shrink
        record = {"post": "interpolate", "selected_by": "holdout", "metric": metric}
        if hold is not None:
            # The child was trained on the fit rows only: its own early-stop holdout picks the ratio directly.
            state, chosen_alpha, scores = _pick_alpha(task, start, state, alphas, hold, metric)
            record.update(alpha=chosen_alpha, scores=scores, holdout_rows=len(hold.y), refit=False)
            history.append(record)
            continue
        if n < 2:
            raise ValueError("interpolate on a training holdout needs at least two training rows")
        fraction = float(op.get("fraction", INTERPOLATE_HOLDOUT))
        count = min(n - 1, max(1, int(round(fraction * n))))
        order = np.random.default_rng(np.random.SeedSequence([base_seed, parent.meta["steps"], 2])).permutation(n)
        sub_hold_index, sub_fit_index = np.sort(order[:count]), np.sort(order[count:])
        sub_fit, sub_hold = subset(train, sub_fit_index), subset(train, sub_hold_index)
        sub_weight = _row_weights(plan, labels, sub_fit_index, n)
        sub_val = val if plan.early_stop is not None and plan.early_stop["source"] == "validation" else None
        sub_start, sub_state = _fit_members(parent, sub_fit, sub_weight, plan, base_seed, hold=None, val=sub_val,
                                            deadline=None, history=[])
        for earlier in plan.post[:position]:
            if earlier["op"] == "solve_output":
                sub_state = solve_output(sub_state, sub_fit, float(earlier.get("ridge", 1e-3)), sub_weight)
        _, chosen_alpha, scores = _pick_alpha(task, sub_start, sub_state, alphas, sub_hold, metric)
        state = interpolate(start, state, chosen_alpha)
        record.update(alpha=chosen_alpha, scores=scores, holdout_rows=count, fraction=fraction, refit=True)
        history.append(record)
    state.digests = {}
    validate_state(state)
    seconds = time.monotonic() - started
    return Trained(state=state, history=history, seconds=seconds, steps_added=state.meta["steps"] - parent.meta["steps"])
