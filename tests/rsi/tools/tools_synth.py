"""Synthetic data and a fake parent for the toolbox tests."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from rsi.core.types import Dataset, ModelState, TaskInfo
from rsi.tools import ToolContext

K = 4
D = 7
SKEW_COL = 0
REGIME_COL = 1
HARD_PAIR = (0, 1)


def make_cls_data(n_per=120, seed=0, new_tail=24):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0, 0, 0], [0.6, 0.6, 0, 0, 0], [3, -3, 3, 0, 0], [-3, 3, -3, 3, 3]], float)
    xs, ys = [], []
    for c in range(K):
        core = centers[c] + rng.normal(size=(n_per, 5))
        skew = np.exp(rng.normal(size=(n_per, 1)) * 2.0 + 3.0)               # spans orders of magnitude
        reg = rng.choice([0.0, 5.0, 10.0], size=(n_per, 1)) + rng.normal(0, 0.05, size=(n_per, 1))
        xs.append(np.hstack([skew, reg, core]))
        ys.append(np.full(n_per, c))
    x = np.vstack(xs)
    y = np.concatenate(ys).astype(np.int64)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]
    n = len(y)
    new = np.zeros(n, bool)
    new[-new_tail:] = True
    group = np.where(new, 2, np.where(np.arange(n) < n // 2, 0, 1)).astype(np.int64)
    return Dataset(x=x, y=y, ids=[f"r{i}" for i in range(n)], new=new, group=group, role="train")


def make_reg_data(n=300, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, D))
    x[:, REGIME_COL] = rng.choice([0.0, 5.0, 10.0], size=n) + rng.normal(0, 0.05, size=n)
    y = 50 + 10 * x[:, 2] + 0.5 * x[:, REGIME_COL] + rng.normal(0, 1, n)
    new = np.zeros(n, bool)
    new[-20:] = True
    group = np.where(new, 1, 0).astype(np.int64)
    return Dataset(x=x, y=y, ids=[f"r{i}" for i in range(n)], new=new, group=group, role="train")


def fit_parent_cls(ds: Dataset, hidden=None) -> ModelState:
    d = ds.x.shape[1]
    mean, scale = ds.x.mean(0), ds.x.std(0) + 1e-9
    z = np.clip((ds.x - mean) / scale, -10, 10)
    w1 = np.eye(d)
    h = np.tanh(z)
    lr = LogisticRegression(max_iter=500).fit(h, ds.y)
    return _state(w1, np.zeros(d), lr.coef_.T.copy(), lr.intercept_.copy(), mean, scale, "classification")


def fit_parent_reg(ds: Dataset) -> ModelState:
    d = ds.x.shape[1]
    mean, scale = ds.x.mean(0), ds.x.std(0) + 1e-9
    h = np.tanh(np.clip((ds.x - mean) / scale, -10, 10))
    A = np.hstack([h, np.ones((len(h), 1))])
    sol = np.linalg.lstsq(A, ds.y, rcond=None)[0]
    return _state(np.eye(d), np.zeros(d), sol[:-1, None].copy(), sol[-1:].copy(), mean, scale, "regression")


def _state(w1, b1, w2, b2, mean, scale, kind):
    trunk = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
    zeros = {k: np.zeros_like(v) for k, v in trunk.items()}
    meta = {"hidden": w1.shape[1], "learning_rate": 0.003, "batch_size": 32, "steps": 100, "epochs": 5,
            "parameter_count": int(sum(v.size for v in trunk.values()))}
    return ModelState(trunk=trunk, adam_first=zeros, adam_second={k: v.copy() for k, v in zeros.items()},
                      mean=mean, scale=scale, meta=meta, extension=None, digests={})


@pytest.fixture(scope="session")
def cls_ctx():
    train = make_cls_data(seed=0)
    val = make_cls_data(seed=5, n_per=40, new_tail=6)
    val.role = "validation"
    task = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True,
                    classes=["c0", "c1", "c2", "c3"], paths=[f"p{i}" for i in range(train.x.shape[1])])
    parent = fit_parent_cls(train)
    return ToolContext(parent=parent, train=train, val=val, task=task, report={"flags": []}, budget_s=60.0)


@pytest.fixture(scope="session")
def reg_ctx():
    train = make_reg_data(seed=1)
    val = make_reg_data(n=80, seed=7)
    val.role = "validation"
    task = TaskInfo(kind="regression", metric="rmse", higher_is_better=False, classes=[],
                    paths=[f"p{i}" for i in range(train.x.shape[1])])
    parent = fit_parent_reg(train)
    return ToolContext(parent=parent, train=train, val=val, task=task, report={"flags": []}, budget_s=60.0)
