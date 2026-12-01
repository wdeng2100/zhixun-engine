"""Task description and public JSONL loading (same flattening rules as the official `baselines.data`).

NumPy only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np

from .types import Dataset, TaskInfo

MAX_BYTES = 128 * 1024 * 1024
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}
_HIGHER = {"higher", "max", "maximize", "higher_is_better", "up"}
_LOWER = {"lower", "min", "minimize", "lower_is_better", "down"}
_DEFAULT_METRIC = {"classification": "macro_f1", "regression": "rmse"}
_METRIC_DIRECTION = {"macro_f1": True, "accuracy": True, "rmse": False, "mae": False}


def task_info(rnd_task: dict, meta: dict) -> TaskInfo:
    """Build TaskInfo from `rnd.task` (task, metric, metric_direction) and the parent metadata."""
    rnd_task = rnd_task or {}
    kind = rnd_task.get("task", meta["task"])
    if kind != meta["task"]:
        raise ValueError(f"rnd.task kind {kind!r} differs from checkpoint task {meta['task']!r}")
    metric = rnd_task.get("metric") or _DEFAULT_METRIC[kind]
    direction = rnd_task.get("metric_direction")
    if isinstance(direction, str) and direction.lower() in _HIGHER:
        higher = True
    elif isinstance(direction, str) and direction.lower() in _LOWER:
        higher = False
    elif metric in _METRIC_DIRECTION:
        higher = _METRIC_DIRECTION[metric]
    else:
        raise ValueError(f"cannot infer direction of metric {metric!r}")
    classes = list(meta["classes"]) if kind == "classification" else []
    return TaskInfo(kind=kind, metric=metric, higher_is_better=higher, classes=classes, paths=list(meta["paths"]))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=reject)


def flatten(inputs) -> tuple[list[str], list[float]]:
    paths, values = [], []

    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN_INPUTS:
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")

    visit(inputs, [], 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    return paths, values


class _Irregular(Exception):
    """Raised by the fast walk when a value needs the reference `flatten` (which reports the error)."""


_NUMBERS = {float, int}
_FLOATS = {float}
_LEAVES = [None] * 4096


def _walk(value, depth: int, values: list, shape: list, checked: set) -> None:
    if depth > 16:
        raise _Irregular
    kind = type(value)
    if kind is dict:
        keys = tuple(sorted(value))
        if keys not in checked:
            if any(not isinstance(k, str) or re.sub(r"[^a-z0-9]", "", k.lower()) in FORBIDDEN_INPUTS for k in keys):
                raise _Irregular
            checked.add(keys)
        shape.append(keys)
        for key in keys:
            _walk(value[key], depth + 1, values, shape, checked)
    elif kind is list:
        shape.append(len(value))
        kinds = set(map(type, value))
        if kinds and kinds <= _NUMBERS and depth < 16:
            # A plain list of numbers (the usual sensor vector): one pass instead of a call per element. A sum that
            # is not finite sends the row to the element-wise walk, which finds the offending value.
            if math.isfinite(sum(value)):
                shape.extend(_LEAVES[:len(value)] if len(value) <= len(_LEAVES) else [None] * len(value))
                values.extend(value if kinds == _FLOATS else map(float, value))
                return
        for child in value:
            _walk(child, depth + 1, values, shape, checked)
    elif kind is float or kind is int:
        if kind is float and not math.isfinite(value):
            raise _Irregular
        shape.append(None)
        values.append(float(value))
    else:
        raise _Irregular


class Flattener:
    """`flatten` with the feature paths cached per input structure.

    The paths depend only on the structure (dict keys and list lengths), so the structure is recorded as a
    tuple and the reference `flatten` runs once per new structure; values, their order and every check
    (forbidden keys, finite non-bool numbers, depth, 1..4096 features) are the same as `flatten`.
    """

    def __init__(self):
        self.paths: dict[tuple, list[str]] = {}
        self.checked: set = set()

    def __call__(self, inputs) -> tuple[list[str], list[float]]:
        values, shape = [], []
        try:
            _walk(inputs, 0, values, shape, self.checked)
        except _Irregular:
            return flatten(inputs)
        if not values or len(values) > 4096:
            return flatten(inputs)
        key = tuple(shape)
        paths = self.paths.get(key)
        if paths is None:
            paths, reference = flatten(inputs)
            if reference != values:
                raise AssertionError("fast flatten disagrees with the reference")
            self.paths[key] = paths
        return paths, values


def load_rows(path, task: TaskInfo, role: str) -> Dataset:
    """Read a public JSONL file (id, inputs, answer); feature order must equal `task.paths`."""
    if role not in ("train", "validation"):
        raise ValueError("role must be 'train' or 'validation'")
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    index = {name: i for i, name in enumerate(task.classes)}
    fast = Flattener()
    ids, features, targets, seen = [], [], [], set()
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json_value(line)
            if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
                raise ValueError(f"line {number}: id, inputs and answer are required")
            identity = row["id"]
            if not isinstance(identity, str) or not identity or identity in seen:
                raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
            current, values = fast(row["inputs"])
            if current != task.paths:
                raise ValueError(f"line {number}: feature schema differs from the checkpoint")
            answer = row["answer"]
            if task.kind == "classification":
                if not isinstance(answer, str) or answer not in index:
                    raise ValueError(f"line {number}: label is outside the checkpoint class list")
                targets.append(index[answer])
            else:
                if isinstance(answer, bool) or not isinstance(answer, (float, int)) or not math.isfinite(answer) or answer < 0:
                    raise ValueError(f"line {number}: target must be a finite nonnegative number")
                targets.append(float(answer))
            ids.append(identity)
            seen.add(identity)
            features.append(values)
    if not ids:
        raise ValueError("dataset is empty")
    n = len(ids)
    return Dataset(x=np.asarray(features, dtype=np.float64),
                   y=np.asarray(targets, dtype=np.int64 if task.kind == "classification" else np.float64),
                   ids=ids, new=np.zeros(n, dtype=bool), group=np.zeros(n, dtype=np.int64), role=role)


def subset(data: Dataset, index: np.ndarray) -> Dataset:
    index = np.asarray(index)
    if index.dtype == bool:
        index = np.flatnonzero(index)
    return Dataset(x=data.x[index], y=data.y[index], ids=[data.ids[i] for i in index], new=data.new[index],
                   group=data.group[index], role=data.role)
