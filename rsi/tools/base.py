"""Tool base class, context, parameter resolution and clipping."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from rsi.core.types import Dataset, ModelState, TaskInfo, TrainPlan


@dataclass
class ToolContext:
    parent: ModelState
    train: Dataset
    val: Dataset              # selection and diagnosis reference only
    task: TaskInfo
    report: dict              # diagnosis report from the strategy layer
    budget_s: float
    # Optional extension (not in the interface agreement): callable x -> parent raw outputs.
    # Needed when the parent carries an extension file; otherwise the trunk forward is used.
    predict_fn: Callable[[np.ndarray], np.ndarray] | None = None


def P(type_: str, range_, default, **extra) -> dict:
    d = {"type": type_, "range": range_, "default": default}
    d.update(extra)
    return d


# Parameters shared by every tool.
COMMON = {
    "epochs": P("int", [1, 30], 5),
    "lr_scale": P("float", [0.1, 3.0], 1.0),
    "seed": P("int", [0, 9999], 0),
}


def _coerce(spec: dict, value: Any):
    t = spec["type"]
    if t == "int":
        if isinstance(value, bool):
            raise ValueError
        f = float(value)
        if not np.isfinite(f):
            raise ValueError
        return int(round(f))
    if t == "float":
        f = float(value)
        if not np.isfinite(f):
            raise ValueError
        return f
    if t == "bool":
        # Strict: JSON booleans as they are; strings true/yes/1 and false/no/0/"" (any case); anything else is a type
        # error (default value, recorded in clipped). bool("false") would be True.
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, str):
            word = value.strip().lower()
            if word in ("true", "yes", "1"):
                return True
            if word in ("false", "no", "0", ""):
                return False
        raise ValueError(f"not a boolean: {value!r}")
    if t == "str":
        return str(value)
    if t == "list_float":
        if isinstance(value, (int, float)):
            value = [value]
        return [float(v) for v in value]
    raise ValueError(t)


def resolve_params(specs: dict, given: dict) -> tuple[dict, dict]:
    """Fill defaults, coerce types and clip to range.

    Returns (values, clipped) where clipped maps name -> {"given", "used"} for
    every value that was replaced (out of range, wrong type) and "_ignored" lists unknown names.
    """
    values: dict = {}
    clipped: dict = {}
    for name, spec in specs.items():
        default = copy.deepcopy(spec["default"])
        if name not in given or given[name] is None:
            values[name] = default
            continue
        raw = given[name]
        try:
            v = _coerce(spec, raw)
        except (TypeError, ValueError):
            values[name] = default
            clipped[name] = {"given": raw, "used": default}
            continue
        t, rng = spec["type"], spec["range"]
        if t in ("int", "float"):
            lo, hi = rng
            u = min(max(v, lo), hi)
            u = int(u) if t == "int" else float(u)
            if u != v:
                clipped[name] = {"given": raw, "used": u}
            v = u
        elif t == "str":
            if v not in rng:
                clipped[name] = {"given": raw, "used": default}
                v = default
        elif t == "list_float":
            lo, hi = rng
            u = [min(max(a, lo), hi) for a in v][: spec.get("max_len", 8)]
            if not u:
                u = default
            if u != v:
                clipped[name] = {"given": raw, "used": u}
            v = u
        values[name] = v
    ignored = sorted(k for k in given if k not in specs)
    if ignored:
        clipped["_ignored"] = ignored
    return values, clipped


class BaseTool:
    name: str = ""
    summary: str = ""
    params: dict = {}
    symptoms: list[str] = []
    risks: str = ""

    def __init__(self):
        assert len(self.summary) <= 200, self.name
        self.params = {**COMMON, **self.params}

    # -- helpers ---------------------------------------------------------
    def resolve(self, given: dict) -> tuple[dict, dict]:
        return resolve_params(self.params, given)

    @staticmethod
    def clip_extra(values: dict, clipped: dict, name: str, lo, hi) -> None:
        """Clip a value again against a data dependent range."""
        v = values[name]
        u = min(max(v, lo), hi)
        if u != v:
            prev = clipped.get(name, {}).get("given", v)
            clipped[name] = {"given": prev, "used": u}
            values[name] = u

    def make_plan(self, ctx: ToolContext, values: dict, clipped: dict, **fields) -> TrainPlan:
        params = dict(values)
        if clipped:
            params["clipped"] = clipped
        lr = None
        if abs(values["lr_scale"] - 1.0) > 1e-12:
            base = float(ctx.parent.meta.get("learning_rate", 0.0) or 0.0)
            lr = base * values["lr_scale"] if base > 0 else None
        return TrainPlan(tool=self.name, params=params, epochs=int(values["epochs"]),
                         learning_rate=lr, seed=int(values["seed"]), **fields)

    def plans(self, ctx: ToolContext, **params) -> list[TrainPlan]:
        values, clipped = self.resolve(params)
        return self._plans(ctx, values, clipped)

    def _plans(self, ctx: ToolContext, values: dict, clipped: dict) -> list[TrainPlan]:
        raise NotImplementedError
