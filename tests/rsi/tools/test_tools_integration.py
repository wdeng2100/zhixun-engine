"""Train every tool for one epoch on a small slice of the public official data.

Skipped until rsi.core exposes train/load_model/load_rows/export (written by the
training-core track). Only public train/validation files and the official
checkpoints are read.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rsi.core.types import Dataset, TaskInfo
from rsi.tools import ToolContext, registry

try:
    from rsi.core import export, load_model, load_rows, train as core_train
except ImportError as exc:  # training core not available yet
    pytest.skip(f"rsi.core not ready: {exc}", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "official_1_0_4"
N_ROWS = 300
N_NEW = 20


def _slice(ds: Dataset, idx: np.ndarray) -> Dataset:
    return replace(ds, x=ds.x[idx], y=ds.y[idx], ids=[ds.ids[i] for i in idx],
                   new=ds.new[idx], group=ds.group[idx])


def _build(pkg: str, tmp_path: Path):
    base = ROOT / pkg
    info = json.loads((base / "baseline-info.json").read_text(encoding="utf-8"))
    parent = load_model(base)
    meta = parent.meta
    kind = info["task"]
    task = TaskInfo(kind=kind, metric="macro_f1" if kind == "classification" else "rmse",
                    higher_is_better=kind == "classification",
                    classes=list(meta.get("classes", [])) if kind == "classification" else [],
                    paths=list(meta["paths"]))
    tr = load_rows(base / "public" / "train.jsonl", task, "train")
    va = load_rows(base / "public" / "validation.jsonl", task, "validation")
    rng = np.random.default_rng(0)
    tr = _slice(tr, np.sort(rng.choice(len(tr.y), min(N_ROWS, len(tr.y)), replace=False)))
    va = _slice(va, np.sort(rng.choice(len(va.y), min(N_ROWS, len(va.y)), replace=False)))
    tr.new[-N_NEW:] = True
    tr.group[-N_NEW:] = 1
    ctx = ToolContext(parent=parent, train=tr, val=va, task=task, report={"flags": []}, budget_s=120.0)
    return ctx, info


def _finite(state) -> bool:
    arrays = list(state.trunk.values()) + [state.mean, state.scale]
    return all(np.all(np.isfinite(a)) for a in arrays)


@pytest.mark.parametrize("pkg", ["A", "B", "C"])
def test_every_tool_trains_one_epoch(pkg, tmp_path):
    ctx, _ = _build(pkg, tmp_path)
    ran = 0
    for name, tool in registry().items():
        plans = tool.plans(ctx, epochs=1)
        for k, plan in enumerate(plans):
            trained = core_train(ctx.parent, ctx.train, plan, val=ctx.val, budget_s=ctx.budget_s)
            assert _finite(trained.state), name
            assert trained.steps_added > 0 or plan.post, name
            out = export(trained, tmp_path / f"{pkg}_{name}_{k}", parent=ctx.parent, plan=plan,
                         inputs={}, val_before={}, val_after={})
            assert out["checkpoint_paths"], name
            ran += 1
    assert ran >= 10
