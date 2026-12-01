"""Small fakes for strategy tests (no training core needed)."""
from __future__ import annotations

import numpy as np

from rsi.core.types import Dataset, ModelState, TaskInfo, TrainPlan, Trained

REG = TaskInfo(kind="regression", metric="rmse", higher_is_better=False, classes=[], paths=["a", "b"])
CLS = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True, classes=["p", "q", "r"], paths=["a", "b"])


def entry(name, kind="train", tool=None, new=1.0, old=1.0, all_=None, per_row_new=None, holdout=None,
          qualified=True, task=REG):
    """A race entry with regression-style errors (error == loss == RMSE)."""
    all_ = (new + old) / 2 if all_ is None else all_
    sign = -1 if task.higher_is_better else 1
    e = {"name": name, "kind": kind, "tool": tool if tool is not None else (None if kind != "train" else name),
         "ok": True, "qualified": qualified, "checks": [] if qualified else ["bad"],
         "error": {"all": all_, "new": new, "old": old},
         "loss": {"all": sign * all_, "new": sign * new, "old": sign * old},
         "metrics": {"all": {"metric": all_}, "new": {"metric": new}, "old": {"metric": old}},
         "per_row_new": None if per_row_new is None else np.asarray(per_row_new, float), "seconds": 0.1}
    if holdout is not None:
        e["holdout"] = holdout
    return e


def report(tier="jump", evidence="strong", flags=()):
    return {"tier": tier, "evidence": evidence, "flags": list(flags)}


def dataset(x, y, role="train", new=None, group=None):
    x = np.asarray(x, float)
    n = len(x)
    return Dataset(x=x, y=np.asarray(y), ids=[f"r{i}" for i in range(n)],
                   new=np.zeros(n, bool) if new is None else np.asarray(new, bool),
                   group=np.zeros(n, np.int64) if group is None else np.asarray(group, np.int64), role=role)


def state(bias=0.0, steps=10, hidden=2, d=2, out=1):
    trunk = {"w1": np.zeros((d, hidden)), "b1": np.zeros(hidden), "w2": np.zeros((hidden, out)), "b2": np.full(out, bias)}
    zeros = {k: np.zeros_like(v) for k, v in trunk.items()}
    count = sum(v.size for v in trunk.values())
    meta = {"steps": steps, "hidden": hidden, "parameter_count": count, "learning_rate": 0.003, "seed": 1}
    return ModelState(trunk=trunk, adam_first=dict(zeros), adam_second={k: v.copy() for k, v in zeros.items()},
                      mean=np.zeros(d), scale=np.ones(d), meta=meta, extension=None, digests={})


class FakeCore:
    """Regression model predicting a constant (b2); train() moves b2 by plan.params['shift']."""

    def __init__(self, sleep=None):
        self.trained = []
        self.sleep = sleep

    def evaluate(self, model, data, task, mask=None):
        y = np.asarray(data.y, float)
        if mask is not None:
            y = y[np.asarray(mask, bool)]
        pred = np.full(len(y), float(model.trunk["b2"][0]))
        err = pred - y
        return {"metric": float(np.sqrt(np.mean(err ** 2))), "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))), "per_row_error": np.abs(err), "signed_error": err, "n": len(y)}

    def train(self, parent, train, plan, *, val=None, budget_s=None):
        if self.sleep:
            self.sleep(plan)
        if plan.params.get("fail"):
            raise RuntimeError("tool failed")
        s = state(float(parent.trunk["b2"][0]) + float(plan.params.get("shift", 0.0)), parent.meta["steps"] + 5)
        self.trained.append((plan.tool, len(train.y)))
        return Trained(state=s, history=[], seconds=0.0, steps_added=5)


class FakeTool:
    def __init__(self, name, symptoms=(), shift=0.0):
        self.name, self.summary, self.symptoms, self.risks = name, f"{name} tool", list(symptoms), "none"
        self.params = {"epochs": {"type": "int", "range": [1, 30], "default": 5}}
        self.shift = shift

    def plans(self, ctx, **params):
        return [TrainPlan(tool=self.name, params={"shift": self.shift, **params})]
