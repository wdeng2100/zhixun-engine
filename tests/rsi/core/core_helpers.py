"""Shared helpers for the rsi.core tests (public official data only)."""
from __future__ import annotations

from dataclasses import replace
import functools
import importlib.util
from pathlib import Path

import numpy as np

from rsi.core import load_model, load_rows, task_info
from rsi.core.types import Dataset

PROJECT = Path(__file__).resolve().parents[3]
OFFICIAL = PROJECT / "data" / "raw" / "official_1_0_4"
PACKAGES = ("A", "B", "C")


@functools.lru_cache(maxsize=None)
def official_module(package: str):
    """Import the official baselines/model.py of a package by file path."""
    path = OFFICIAL / package / "baselines" / "model.py"
    spec = importlib.util.spec_from_file_location(f"official_model_{package}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parent(package: str):
    return load_model(OFFICIAL / package)


def task(package: str):
    return task_info({}, parent(package).meta)


@functools.lru_cache(maxsize=None)
def _rows(package: str, role: str) -> Dataset:
    name = "train.jsonl" if role == "train" else "validation.jsonl"
    return load_rows(OFFICIAL / package / "public" / name, task(package), role)


def rows(package: str, role: str = "train", limit: int | None = None, seed: int = 0) -> Dataset:
    data = _rows(package, role)
    data = replace(data, x=data.x.copy(), y=data.y.copy(), ids=list(data.ids), new=data.new.copy(), group=data.group.copy())
    if limit is not None and limit < len(data.y):
        index = np.sort(np.random.default_rng(seed).choice(len(data.y), limit, replace=False))
        data = take(data, index)
    return data


def take(data: Dataset, index) -> Dataset:
    index = np.asarray(index)
    return replace(data, x=data.x[index], y=data.y[index], ids=[data.ids[i] for i in index],
                   new=data.new[index], group=data.group[index])


def few_level_columns(data: Dataset, max_levels: int = 12, count: int = 2) -> list[int]:
    """Columns with the fewest distinct values (found from data, not hard-coded)."""
    levels = [(len(np.unique(data.x[:, j])), j) for j in range(data.x.shape[1])]
    chosen = [j for n, j in sorted(levels) if 1 < n <= max_levels][:count]
    return chosen or [sorted(levels)[-1][1]]


def skewed_columns(data: Dataset, count: int = 3) -> list[int]:
    """Positive columns with the largest max/median magnitude ratio."""
    magnitude = np.abs(data.x)
    ratio = (magnitude.max(axis=0) + 1e-12) / (np.median(magnitude, axis=0) + 1e-12)
    return [int(j) for j in np.argsort(-ratio)[:count]]


def assert_states_equal(a, b, rtol=0.0, atol=0.0):
    for group in ("trunk", "adam_first", "adam_second"):
        for name in getattr(a, group):
            np.testing.assert_allclose(getattr(a, group)[name], getattr(b, group)[name], rtol=rtol, atol=atol)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.scale, b.scale)
    assert (a.extension is None) == (b.extension is None)
    if a.extension is not None:
        assert a.extension["spec"] == b.extension["spec"]
        for group in ("params", "adam_first", "adam_second", "fixed"):
            assert set(a.extension[group]) == set(b.extension[group])
            for name in a.extension[group]:
                np.testing.assert_allclose(a.extension[group][name], b.extension[group][name], rtol=rtol, atol=atol)


def variant_plans(package: str, data: Dataset) -> dict:
    """Plans covering every structural variant (trunk, widen, branch inputs, novelty gate, calibration)."""
    from rsi.core import BranchSpec, TrainPlan

    regression = parent(package).meta["task"] == "regression"
    regimes = few_level_columns(data)
    skewed = skewed_columns(data)
    plans = {
        "trunk": TrainPlan(tool="plain", params={}, epochs=1),
        "widen": TrainPlan(tool="widen", params={}, epochs=2, widen=8, learning_rate=0.01),
        "branch": TrainPlan(tool="branch", params={}, epochs=2, learning_rate=0.01,
                            branch=BranchSpec(hidden=6, derived=["arcsinh", "abs", "square"],
                                              derived_columns=skewed, regime_columns=regimes, seed=3)),
        "gate": TrainPlan(tool="branch", params={}, epochs=2, learning_rate=0.01,
                          branch=BranchSpec(hidden=4, novelty_gate=True, seed=5)),
    }
    if regression:
        plans["calibration"] = TrainPlan(tool="calibrate", params={}, epochs=2, learning_rate=0.01,
                                         calibration="monotone")
        plans["all"] = TrainPlan(tool="mix", params={}, epochs=2, learning_rate=0.01, widen=4, calibration="monotone",
                                 branch=BranchSpec(hidden=5, novelty_gate=True, derived=["arcsinh"],
                                                   derived_columns=skewed, regime_columns=regimes, seed=7))
    else:
        plans["all"] = TrainPlan(tool="mix", params={}, epochs=2, learning_rate=0.01, widen=4,
                                 branch=BranchSpec(hidden=5, novelty_gate=True, derived=["square"],
                                                   derived_columns=skewed, regime_columns=regimes, seed=7))
    return plans


def with_new_rows(data: Dataset, share: float = 0.2) -> Dataset:
    data = replace(data, new=data.new.copy(), group=data.group.copy())
    count = max(1, int(len(data.y) * share))
    data.new[-count:] = True
    data.group[-count:] = 1
    return data
