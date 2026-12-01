"""Post operation output_affine: picked on validation objects without training rows, folded into the output layer."""
from dataclasses import replace

import numpy as np

from core_helpers import parent, rows
from rsi.core import TrainPlan, forward, postops, train
from rsi.tools import ToolContext, registry
from rsi.tools.analyzers import object_weights


def _b():
    return parent("B"), rows("B", "train"), rows("B", "validation")


def _record(trained):
    return [r for r in trained.history if r.get("post") == "output_affine"][0]


def test_output_affine_is_registered_and_regression_only():
    assert postops.known("output_affine") and not postops.known("no_such_operation")
    p = parent("A")
    plan = TrainPlan(tool="output_affine", params={}, epochs=1, post=[{"op": "output_affine"}])
    try:
        train(p, rows("A", "train"), plan, val=rows("A", "validation"))
    except ValueError as exc:
        assert "regression only" in str(exc)
    else:
        raise AssertionError("classification must be refused")


def test_output_affine_folds_the_chosen_pair_into_the_official_output_layer():
    p, data, val = _b()
    base = train(p, data, TrainPlan(tool="plain", params={}, epochs=1, seed=3))
    tuned = train(p, data, TrainPlan(tool="output_affine", params={}, epochs=1, seed=3, post=[{"op": "output_affine"}]),
                  val=val)
    rec = _record(tuned)
    assert rec["applied"] and rec["objects"] == 3 and rec["ratio"] < rec["identity_ratio"] - 0.05
    assert rec["worst"] <= postops.AFFINE_WORST_CAP
    # Same network apart from the output layer; no extension; prediction = max(0, a * raw + b).
    assert tuned.state.extension is None
    for name in ("w1", "b1"):
        assert np.array_equal(tuned.state.trunk[name], base.state.trunk[name])
    raw = forward.model_output(base.state, val.x)[:, 0] * p.meta["target_scale"] + p.meta["target_mean"]
    expected = np.maximum(0.0, rec["scale"] * raw + rec["shift"])
    assert np.allclose(forward.predict(tuned.state, val.x), expected, rtol=0, atol=1e-6)


def test_output_affine_keeps_the_model_when_no_object_is_unseen():
    p, data, val = _b()
    seen = replace(val, ids=list(data.ids[:len(val.ids)]))       # every validation object has training rows
    tuned = train(p, data, TrainPlan(tool="output_affine", params={}, epochs=1, seed=3, post=[{"op": "output_affine"}]),
                  val=seen)
    rec = _record(tuned)
    assert not rec["applied"] and "without training rows" in rec["why"]


def test_object_weights_give_every_object_the_same_total_weight():
    ids = [f"dev_A_{i:03d}" for i in range(90)] + [f"dev_B_{i:03d}" for i in range(10)]
    w, info = object_weights(ids)
    assert info["structure"] and info["objects"] == 2 and abs(w.mean() - 1.0) < 1e-12
    assert abs(w[:90].sum() - w[90:].sum()) < 1e-9
    flat, info = object_weights([f"r{i}" for i in range(20)])
    assert not info["structure"] and np.all(flat == 1.0)


def test_new_tools_plan_only_where_they_apply():
    tools = registry()
    p, data, val = _b()
    ctx = ToolContext(parent=p, train=data, val=val, task=None, report={}, budget_s=30)
    from rsi.core.types import TaskInfo
    ctx.task = TaskInfo(kind="regression", metric="rmse", higher_is_better=False, classes=[], paths=p.meta["paths"])
    plan = tools["output_affine"].plans(ctx)[0]
    assert plan.post == [{"op": "output_affine"}] and plan.sample_weight is not None
    assert tools["object_balance"].plans(ctx)[0].params["objects"] == 9
    ctx.task = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True, classes=["a"], paths=p.meta["paths"])
    assert tools["output_affine"].plans(ctx) == []


def test_object_weights_pool_rows_without_an_object_by_arrival_stage():
    ids = [f"dev_A_{i:03d}" for i in range(60)] + [f"dev_B_{i:03d}" for i in range(40)] + [f"x{i:x}q" for i in range(8)]
    group = np.array([0] * 100 + [1] * 8)
    w, info = object_weights(ids, 1.0, group)
    assert info["objects"] == 3                       # the eight loose rows count as one object of stage 1
    assert abs(w[100:].sum() - w[:60].sum()) < 1e-9


def test_network_continues_toward_the_residual_when_the_parent_carries_trees():
    """Plain training from a parent with residual trees keeps the trees' share out of the network target, so the
    child stays close to the parent instead of adding the correction twice."""
    from core_helpers import parent as official
    from rsi.core import metrics
    from rsi.core.types import TaskInfo
    p, data, val = official("C"), rows("C", "train", limit=4000, seed=0), rows("C", "validation", limit=1500)
    task = TaskInfo(kind="regression", metric="rmse", higher_is_better=False, classes=[], paths=p.meta["paths"])
    boosted = train(p, data, TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                                       post=[{"op": "tree_residual", "rounds": 30}]), val=val)
    assert boosted.state.extension["spec"].get("tree")
    child = train(boosted.state, data, TrainPlan(tool="plain", params={}, epochs=1, seed=3))
    assert child.state.extension["spec"].get("tree")              # the trees travel with the child
    before = metrics.evaluate(boosted.state, val, task)["metric"]
    after = metrics.evaluate(child.state, val, task)["metric"]
    assert abs(after - before) / before < 0.03


def test_output_affine_parent_gain_keeps_the_trained_output_for_a_small_re_pick():
    """affine_keep_gain: a pair that beats the parent on the probe objects by less than parent_gain is not folded in;
    the trained output stays, and a pair that clears the margin is the same pair as without the rule."""
    p, data, val = _b()
    base = train(p, data, TrainPlan(tool="plain", params={}, epochs=1, seed=3))
    free = _record(train(p, data, TrainPlan(tool="output_affine", params={}, epochs=1, seed=3,
                                            post=[{"op": "output_affine"}]), val=val))
    assert free["applied"]
    strict = train(p, data, TrainPlan(tool="output_affine", params={}, epochs=1, seed=3,
                                      post=[{"op": "output_affine", "parent_gain": 1.0 - free["ratio"] + 0.01}]), val=val)
    rec = _record(strict)
    assert not rec["applied"] and "kept" in rec["why"] and rec["picked"]["scale"] == free["scale"]
    assert np.array_equal(forward.predict(strict.state, val.x), forward.predict(base.state, val.x))
    loose = _record(train(p, data, TrainPlan(tool="output_affine", params={}, epochs=1, seed=3,
                                             post=[{"op": "output_affine", "parent_gain": 1.0 - free["ratio"] - 0.01}]),
                          val=val))
    assert loose["applied"] and (loose["scale"], loose["shift"]) == (free["scale"], free["shift"])


def test_output_affine_tool_asks_for_parent_gain_only_in_listed_rounds_with_new_validation_rows():
    from rsi.core.types import TaskInfo
    from rsi.tools.library import affine_keep_gain
    p, data, val = _b()
    task = TaskInfo(kind="regression", metric="rmse", higher_is_better=False, classes=[], paths=p.meta["paths"])
    arrival = replace(val, new=np.arange(len(val.y)) < 4)
    th = {"affine_keep_gain": 0.05}
    ctx = ToolContext(parent=p, train=data, val=arrival, task=task, report={"evidence": "weak"}, budget_s=30)
    assert affine_keep_gain(ctx, th) == 0.05
    assert affine_keep_gain(ctx, {}) is None                                         # default: off
    assert affine_keep_gain(replace(ctx, report={"evidence": "medium"}), th) is None  # default scope: weak only
    assert affine_keep_gain(replace(ctx, report={"evidence": "medium"}),
                            dict(th, affine_arrival_evidence=["weak", "medium"])) == 0.05
    stage0 = replace(ctx, val=replace(val, new=np.zeros(len(val.y), bool)))           # first stage stays as it is
    assert affine_keep_gain(stage0, th) is None


def test_output_affine_tool_plan_carries_parent_gain_from_the_thresholds(tmp_path, monkeypatch):
    import json
    from rsi.core.types import TaskInfo
    p, data, val = _b()
    task = TaskInfo(kind="regression", metric="rmse", higher_is_better=False, classes=[], paths=p.meta["paths"])
    ctx = ToolContext(parent=p, train=data, val=replace(val, new=np.arange(len(val.y)) < 4), task=task,
                      report={"evidence": "weak"}, budget_s=30)
    tool = registry()["output_affine"]
    assert tool.plans(ctx)[0].post == [{"op": "output_affine"}]
    path = tmp_path / "th.json"
    path.write_text(json.dumps({"affine_keep_gain": 0.05}), encoding="utf-8")
    monkeypatch.setenv("RSI_THRESHOLDS", str(path))
    assert tool.plans(ctx)[0].post == [{"op": "output_affine", "parent_gain": 0.05}]
