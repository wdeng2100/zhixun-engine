"""Output shift by the mean error on arrived objects (rsi.core.addon_tree.output_shift, rsi.tools.extra_c.NewShift)."""
from dataclasses import replace

import numpy as np
import pytest

from core_helpers import parent, rows
from rsi.core import TrainPlan, export, forward, train
from rsi.core.addon_tree import object_key, shift_estimate
from rsi.core.predictor import Predictor

OFFSET = 15.0


def _arrived(n_objects=12, offset=OFFSET, limit=4000):
    """C training rows; the rows of n_objects engines are marked as arrived (group 1, new) with labels + offset."""
    data = rows("C", "train", limit=limit, seed=3)
    keys = np.array([object_key(i) for i in data.ids])
    chosen = sorted(set(keys.tolist()))[:n_objects]
    mark = np.isin(keys, chosen)
    y = data.y.copy()
    y[mark] += offset
    return replace(data, y=y, new=mark, group=mark.astype(np.int64)), mark


_TREE_PARENT = {}


def _tree_parent():
    """The official C parent with a small residual-tree extension, fitted on the stage-0 rows of _arrived()."""
    if "state" not in _TREE_PARENT:
        data, _ = _arrived()
        stage0 = replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64))
        _TREE_PARENT["state"] = train(parent("C"), stage0, TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                                                                     post=[{"op": "tree_residual", "rounds": 15}])).state
    return _TREE_PARENT["state"]


def _shift_plan(step=1.0, min_objects=10, base=None, total_cap=1.0):
    lr = parent("C").meta["learning_rate"] * 1e-3
    post = [] if base is None else list(base)
    post.append({"op": "output_shift", "step": step, "min_objects": min_objects, "total_cap": total_cap})
    return TrainPlan(tool="new_shift", params={}, epochs=1, learning_rate=lr, seed=3,
                     freeze=("w1", "b1", "w2", "branch", "calib"), post=post)


def _record(trained):
    return [r for r in trained.history if r.get("post") == "output_shift"][0]


def test_estimate_is_row_weighted_with_object_clustered_error():
    pred = np.array([0.0, 0.0, 0.0, 10.0])
    y = np.zeros(4)
    est = shift_estimate(pred, y, ["a_1", "a_2", "a_3", "b_1"])
    assert est["objects"] == 2 and est["b_hat"] == pytest.approx(2.5)
    assert est["se"] == pytest.approx(np.std([0.0, 10.0], ddof=1) / np.sqrt(2))


def test_shift_folded_into_b2_moves_every_prediction():
    data, mark = _arrived()
    p = parent("C")
    trained = train(p, data, _shift_plan())
    rec = _record(trained)
    assert rec["applied"] and rec["where"] == "output bias b2" and rec["objects"] == 12
    limit = min(0.1, 0.03) * p.meta["target_scale"]       # step limit and the reviewed cumulative limit
    assert rec["delta"] == pytest.approx(float(np.clip(-rec["b_hat"], -limit, limit)), abs=1e-6)
    # raising the arrived labels by OFFSET lowers the estimated mean error by exactly OFFSET
    plain_data, _ = _arrived(offset=0.0)
    assert _record(train(p, plain_data, _shift_plan()))["b_hat"] - rec["b_hat"] == pytest.approx(OFFSET, abs=1e-3)   # records keep 6 decimals
    base = train(p, data, replace(_shift_plan(), post=[])).state
    val = rows("C", "validation", limit=300)
    a, b = forward.predict(trained.state, val.x), forward.predict(base, val.x)
    keep = b > abs(rec["delta"]) + 1.0          # rows that a downward shift does not clip at 0
    assert np.allclose(a[keep] - b[keep], rec["delta"], atol=1e-4)   # record keeps 6 decimals


def test_half_step_and_too_few_objects():
    data, _ = _arrived()
    half = _record(train(parent("C"), data, _shift_plan(step=0.5)))
    full = _record(train(parent("C"), data, _shift_plan(step=1.0)))
    assert half["applied"] and abs(half["delta"]) <= abs(full["delta"]) + 1e-9
    assert half["delta"] == pytest.approx(0.5 * full["delta"], abs=1e-6)     # half of the bounded full shift
    few = _record(train(parent("C"), data, _shift_plan(min_objects=20)))
    assert not few["applied"] and "fewer than 20" in few["why"]


def test_shift_with_tree_extension_moves_after_the_bounds(tmp_path):
    data, _ = _arrived()
    p = parent("C")
    tree = [{"op": "tree_residual", "rounds": 20}]
    first = train(p, replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64)),
                  TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3, post=tree)).state
    plan = _shift_plan()
    trained = train(first, data, plan)
    rec = _record(trained)
    assert rec["applied"] and rec["where"].startswith("tree extension")
    assert rec["rise_share"] > 0.95       # the bounds move with the shift; only rows clipped at 0 rise less
    spec = trained.state.extension["spec"]["tree"]
    assert spec["shift_units"] == pytest.approx(rec["delta"] / p.meta["target_scale"], rel=1e-4)
    export(trained, tmp_path / "m", parent=first, plan=plan, inputs={}, val_before={}, val_after={})
    val = rows("C", "validation", limit=200)
    assert np.array_equal(Predictor(tmp_path / "m").predict_x(val.x), forward.predict(trained.state, val.x))


def test_tool_applicability():
    from rsi.core import task_info
    from rsi.tools import registry
    from rsi.tools.base import ToolContext
    tools = registry()
    data, _ = _arrived()
    val = rows("C", "validation", limit=100)

    def ctx(train_rows, package="C", v=val):
        model = _tree_parent() if package == "C" else parent(package)
        return ToolContext(parent=model, train=train_rows, val=v, task=task_info({}, model.meta),
                           report={}, budget_s=60)

    plan = tools["new_shift"].plans(ctx(data))[0]
    assert plan.epochs == 1 and plan.freeze == ("w1", "b1", "w2", "branch", "calib")
    assert plan.post[0] == {"op": "output_shift", "step": 1.0, "min_objects": 10, "cap_share": 0.1, "total_cap": 0.03}
    assert tools["new_shift_half"].plans(ctx(data))[0].post[0]["step"] == 0.5
    few, _ = _arrived(n_objects=5)
    assert tools["new_shift"].plans(ctx(few)) == []                       # fewer than 10 arrived objects
    stage0 = replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64))
    assert tools["new_shift"].plans(ctx(stage0)) == []                    # no arrival
    a = rows("A", "train", limit=200)
    a = replace(a, new=np.ones(len(a.y), bool), group=np.ones(len(a.y), np.int64))
    assert tools["new_shift"].plans(ctx(a, "A", rows("A", "validation", limit=50))) == []   # classification
    b = rows("B", "train", limit=200)
    b = replace(b, new=np.arange(len(b.y)) < 20, group=(np.arange(len(b.y)) < 20).astype(np.int64))
    assert tools["new_shift"].plans(ctx(b, "B", rows("B", "validation", limit=50))) == []   # one bearing arrives


def test_no_candidate_on_a_parent_without_the_tree_extension():
    """Platform trial 7: on B (parent = output_affine, no tree extension) the shift was folded into b2 and lowered
    the score. A regression parent without the residual-tree extension gets no plan, also with >= 10 objects."""
    from rsi.core import task_info
    from rsi.tools import registry
    from rsi.tools.base import ToolContext
    from rsi.tools.extra_c import arrived_objects
    data, _ = _arrived()
    val = rows("C", "validation", limit=100)
    bare = ToolContext(parent=parent("C"), train=data, val=val, task=task_info({}, parent("C").meta), report={},
                       budget_s=60)
    assert arrived_objects(bare) >= 10 and parent("C").extension is None
    assert registry()["new_shift"].plans(bare) == [] and registry()["new_shift_half"].plans(bare) == []
    tree = ToolContext(parent=_tree_parent(), train=data, val=val, task=bare.task, report={}, budget_s=60)
    for name, step in (("new_shift", 1.0), ("new_shift_half", 0.5)):
        plan = registry()[name].plans(tree)[0]
        assert plan.post == [{"op": "output_shift", "step": step, "min_objects": 10, "cap_share": 0.1, "total_cap": 0.03}]
        assert plan.epochs == 1 and plan.freeze == ("w1", "b1", "w2", "branch", "calib")


def test_cumulative_shift_stays_inside_total_cap():
    from rsi.core.addon_tree import shift_total
    data, _ = _arrived(offset=-40.0)              # the model is far too high on the arrived rows
    p = parent("C")
    ts = p.meta["target_scale"]
    first = train(p, data, _shift_plan(total_cap=0.03))
    rec = _record(first)
    assert rec["applied"] and rec["nominal_delta"] < -0.03 * ts and rec["delta"] == pytest.approx(-0.03 * ts, abs=1e-6)
    assert shift_total(first.state) * ts == pytest.approx(-0.03 * ts, abs=1e-6)
    again = _record(train(first.state, data, _shift_plan(total_cap=0.03)))
    assert not again["applied"] and "limit" in again["why"]      # already at the cumulative limit
    back, _ = _arrived(offset=+40.0)
    up = _record(train(first.state, back, _shift_plan(total_cap=0.03)))
    assert up["applied"] and up["shift_after"] <= 0.03 * ts + 1e-6   # moving back is allowed, inside the cap


def test_zero_or_missing_shift_leaves_output_unchanged():
    from rsi.core import addon_tree
    import copy
    data, _ = _arrived()
    first = train(parent("C"), replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64)),
                  TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                            post=[{"op": "tree_residual", "rounds": 15}])).state
    val = rows("C", "validation", limit=300)
    ref = forward.predict(first, val.x)
    for value in (None, 0.0):
        s = copy.deepcopy(first)
        if value is None:
            s.extension["spec"]["tree"].pop("shift_units", None)
        else:
            s.extension["spec"]["tree"]["shift_units"] = value
        assert np.array_equal(forward.predict(s, val.x), ref)
        assert np.array_equal(np.concatenate([forward.predict(s, val.x[i:i + 1]) for i in range(20)]),
                              np.concatenate([forward.predict(first, val.x[i:i + 1]) for i in range(20)]))


def test_exported_shift_single_row_equals_batch(tmp_path):
    data, _ = _arrived()
    p = parent("C")
    first = train(p, replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64)),
                  TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                            post=[{"op": "tree_residual", "rounds": 15}])).state
    plan = _shift_plan()
    trained = train(first, data, plan)
    assert _record(trained)["applied"]
    export(trained, tmp_path / "m", parent=first, plan=plan, inputs={}, val_before={}, val_after={})
    pred = Predictor(tmp_path / "m")
    val = rows("C", "validation", limit=60)
    for i in range(len(val.y)):
        row = {"sensors": val.x[i, :21].tolist(), "settings": val.x[i, 21:].tolist()}
        assert pred.predict_inputs(row)["value"] == float(pred.predict_x(val.x[i:i + 1])[0])


def test_no_candidate_when_the_cumulative_shift_is_at_its_limit():
    from rsi.core import task_info
    from rsi.tools import registry
    from rsi.tools.base import ToolContext
    data, _ = _arrived(offset=-40.0)
    first = train(_tree_parent(), data, _shift_plan(total_cap=0.03)).state    # at -0.03 x target_scale now
    ctx = ToolContext(parent=first, train=data, val=rows("C", "validation", limit=50),
                      task=task_info({}, first.meta), report={}, budget_s=60)
    assert registry()["new_shift"].plans(ctx) == []
    back, _ = _arrived(offset=+40.0)
    ctx_back = ToolContext(parent=first, train=back, val=ctx.val, task=ctx.task, report={}, budget_s=60)
    assert len(registry()["new_shift"].plans(ctx_back)) == 1                     # moving back is still possible


def _tree_parent_and_sea_arrival(offset=-20.0, n_objects=12):
    """Parent with residual trees; arrived rows = n_objects FD001 engines (one regime, sea level), labels + offset."""
    from rsi.core.addon_tree import _regime
    data = rows("C", "train", limit=12000, seed=5)
    stage0 = replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64))
    first = train(parent("C"), stage0, TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                                                 post=[{"op": "tree_residual", "rounds": 15}])).state
    keys = np.array([object_key(i) for i in data.ids])
    fd001 = sorted({k for k in keys.tolist() if k.startswith("fd001")})[:n_objects]
    mark = np.isin(keys, fd001)
    y = data.y.copy()
    y[mark] += offset
    arrived = replace(data, y=y, new=mark, group=mark.astype(np.int64))
    fixed, spec = first.extension["fixed"], first.extension["spec"]["tree"]
    return first, arrived, _regime(fixed, spec, data.x[mark])


def _regime_plan(**extra):
    lr = parent("C").meta["learning_rate"] * 1e-3
    return TrainPlan(tool="new_shift", params={}, epochs=1, learning_rate=lr, seed=3,
                     freeze=("w1", "b1", "w2", "branch", "calib"),
                     post=[{"op": "output_shift", "step": 1.0, "min_objects": 10, "by": "regime", "min_rows": 100,
                            "total_cap": 1.0, **extra}])


@pytest.fixture
def regime_on():
    from rsi.core import addon_tree
    addon_tree.REGIME_ALLOWED = True
    yield
    addon_tree.REGIME_ALLOWED = None


def test_regime_shift_moves_only_the_regime_with_evidence(regime_on):
    from rsi.core import addon_tree
    first, arrived, k_arr = _tree_parent_and_sea_arrival()
    assert len(set(k_arr.tolist())) == 1                         # FD001 rows: a single regime
    sea = int(k_arr[0])
    trained = train(first, arrived, _regime_plan())
    rec = _record(trained)
    assert rec["applied"] and rec["by"] == "regime"
    moved = [r for r in rec["regimes"] if abs(r.get("delta", 0.0)) > 0]
    assert [r["regime"] for r in moved] == [sea] and moved[0]["objects"] == 12
    assert moved[0]["delta"] < 0                                  # labels lowered: the model is too high there
    val = rows("C", "validation", limit=800)
    fixed, spec = trained.state.extension["fixed"], trained.state.extension["spec"]["tree"]
    k = addon_tree._regime(fixed, spec, val.x)
    base = train(first, arrived, replace(_regime_plan(), post=[])).state
    a, b = forward.predict(trained.state, val.x), forward.predict(base, val.x)
    assert np.array_equal(a[k != sea], b[k != sea])               # other regimes untouched, bit for bit
    keep = (k == sea) & (b > abs(moved[0]["delta"]) + 1.0)     # rows a downward shift does not clip at 0
    assert np.allclose(a[keep] - b[keep], moved[0]["delta"], atol=1e-4)


def test_regime_shift_cap_per_regime_and_needs_trees(tmp_path, regime_on):
    first, arrived, k_arr = _tree_parent_and_sea_arrival(offset=-60.0)
    ts = parent("C").meta["target_scale"]
    capped = _record(train(first, arrived, _regime_plan(total_cap=0.045)))
    sea = [r for r in capped["regimes"] if abs(r.get("delta", 0.0)) > 0][0]
    assert sea["shift_after"] == pytest.approx(-0.03 * ts, abs=1e-5)      # per-regime limit, at most the reviewed 0.03
    assert capped["limits"] == ["total_cap 0.045 cut to 0.03"]
    # no tree extension: the tool makes no candidate and the operation leaves the model alone
    from rsi.core import task_info
    from rsi.tools import registry
    from rsi.tools.base import ToolContext
    ctx = ToolContext(parent=parent("C"), train=arrived, val=rows("C", "validation", limit=50),
                      task=task_info({}, parent("C").meta), report={}, budget_s=60)
    tool = registry()["new_shift"]
    tool.thresholds = {"tree_shift_by_regime": True}          # regime allowed: still needs a tree extension
    assert tool.plans(ctx, by="regime") == []
    tool.thresholds = {}                                      # pooled: still no plan without a tree extension
    assert tool.plans(ctx, by="regime") == [] and registry()["new_shift"].plans(ctx) == []
    tree_ctx = ToolContext(parent=first, train=arrived, val=ctx.val, task=ctx.task, report={}, budget_s=60)
    assert tool.plans(tree_ctx, by="regime")[0].post[0].get("by") is None     # handled as pooled
    assert registry()["new_shift"].plans(tree_ctx)[0].post[0].get("by") is None # pooled op dict unchanged
    plain = _record(train(parent("C"), arrived, _regime_plan()))
    assert not plain["applied"] and "tree extension" in plain["why"]
    # export: single-row prediction equals the one-row batch with a per-regime shift
    plan = _regime_plan()
    trained = train(first, arrived, plan)
    export(trained, tmp_path / "m", parent=first, plan=plan, inputs={}, val_before={}, val_after={})
    pred = Predictor(tmp_path / "m")
    val = rows("C", "validation", limit=40)
    for i in range(len(val.y)):
        row = {"sensors": val.x[i, :21].tolist(), "settings": val.x[i, 21:].tolist()}
        assert pred.predict_inputs(row)["value"] == float(pred.predict_x(val.x[i:i + 1])[0])


def test_pooled_record_reads_out_the_bias_per_regime():
    first, arrived, k_arr = _tree_parent_and_sea_arrival()
    lr = parent("C").meta["learning_rate"] * 1e-3
    plan = TrainPlan(tool="new_shift", params={}, epochs=1, learning_rate=lr, seed=3,
                     freeze=("w1", "b1", "w2", "branch", "calib"),
                     post=[{"op": "output_shift", "step": 1.0, "min_objects": 10, "total_cap": 1.0}])
    rec = _record(train(first, arrived, plan))
    assert rec["applied"] and "by" not in rec
    sea = int(k_arr[0])
    shown = {r["regime"]: r for r in rec["regime_bias"]}
    assert shown[sea]["objects"] == 12 and shown[sea]["b_hat"] == pytest.approx(rec["b_hat"], abs=1e-6)
    assert all(v["rows"] == 0 for r, v in shown.items() if r != sea)


def test_pooled_step_respects_per_regime_totals():
    import copy
    from rsi.core.addon_tree import shift_amount
    first, arrived, k_arr = _tree_parent_and_sea_arrival()
    ts = parent("C").meta["target_scale"]
    conf = {"step": 1.0, "cap_share": 0.1, "total_cap": 0.03}
    est = {"b_hat": -50.0}                                       # asks for a large upward pooled shift
    assert shift_amount(first, est, conf)["delta"] == pytest.approx(0.03 * ts)     # no per-regime array: as before
    s = copy.deepcopy(first)
    n = len(s.extension["fixed"]["tree_zmean"])
    by = np.zeros(n)
    by[int(k_arr[0])] = 0.02 * ts / ts                            # one regime already up by 0.02 x target_scale
    s.extension["fixed"]["tree_shift_by_regime"] = by
    amount = shift_amount(s, est, conf)
    assert amount["delta"] == pytest.approx(0.01 * ts)           # only the room that regime has left
    by[int(k_arr[0])] = 0.05
    assert shift_amount(s, est, conf)["delta"] == 0.0            # that regime is already beyond the limit


def test_nonfinite_contribution_falls_back_to_the_network():
    import copy
    from rsi.core import addon_tree
    data, _ = _arrived()
    first = train(parent("C"), replace(data, new=np.zeros(len(data.y), bool), group=np.zeros(len(data.y), np.int64)),
                  TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                            post=[{"op": "tree_residual", "rounds": 15}])).state
    val = rows("C", "validation", limit=200)
    net = forward.predict(addon_tree._without_trees(first), val.x)
    finite = forward.predict(first, val.x)
    for poison in ("leaf", "shift"):
        s = copy.deepcopy(first)
        if poison == "leaf":
            s.extension["fixed"]["tree_leaf"] = s.extension["fixed"]["tree_leaf"].copy()
            s.extension["fixed"]["tree_leaf"][:] = np.nan
        else:
            s.extension["spec"]["tree"]["shift_units"] = float("inf")
        batch = forward.predict(s, val.x)
        single = np.concatenate([forward.predict(s, val.x[i:i + 1]) for i in range(len(val.y))])
        net_single = np.concatenate([forward.predict(addon_tree._without_trees(first), val.x[i:i + 1])
                                     for i in range(len(val.y))])
        assert np.all(np.isfinite(batch)) and np.all(batch >= 0) and np.all(np.isfinite(single))
        assert np.array_equal(batch, net) and np.array_equal(single, net_single)   # every row fell back
        assert np.allclose(batch, single, atol=1e-9)
    assert not np.array_equal(finite, net)                       # the finite model really differs from the network


def test_model_parameters_cannot_exceed_the_reviewed_limits():
    """astra replay: a parent already at the cumulative limit gets no plan even when the model asks total_cap=0.1;
    out-of-range model parameters are cut and recorded; by="regime" needs the threshold tree_shift_by_regime."""
    from rsi.core import task_info
    from rsi.tools import registry
    from rsi.tools.base import ToolContext
    data, _ = _arrived(offset=-40.0)
    at_limit = train(_tree_parent(), data, _shift_plan(total_cap=0.03)).state
    val = rows("C", "validation", limit=50)
    tool = registry()["new_shift"]
    tool.thresholds = {}
    ctx = ToolContext(parent=at_limit, train=data, val=val, task=task_info({}, at_limit.meta), report={}, budget_s=60)
    assert tool.plans(ctx) == [] and tool.plans(ctx, total_cap=0.1) == []
    fresh = ToolContext(parent=_tree_parent(), train=data, val=val, task=ctx.task, report={}, budget_s=60)
    plan = tool.plans(fresh, total_cap=0.1, cap_share=0.5, min_objects=2)[0]
    assert plan.post[0]["total_cap"] == 0.03 and plan.post[0]["cap_share"] == 0.1 and plan.post[0]["min_objects"] == 10
    cut = plan.params["clipped"]
    assert cut["total_cap"] == {"given": 0.1, "used": 0.03} and cut["cap_share"]["used"] == 0.1
    assert cut["min_objects"]["used"] == 10
    regime = tool.plans(fresh, by="regime")[0]
    assert "by" not in regime.post[0] and regime.params["clipped"]["by"] == {"given": "regime", "used": "pooled"}
    first, arrived, _ = _tree_parent_and_sea_arrival()
    tree_ctx = ToolContext(parent=first, train=arrived, val=val, task=ctx.task, report={}, budget_s=60)
    tool.thresholds = {"tree_shift_by_regime": True}
    assert tool.plans(tree_ctx, by="regime")[0].post[0]["by"] == "regime"
    tool.thresholds = None


def test_operation_holds_the_reviewed_limits_for_any_plan():
    """A plan built directly (not through the tools), e.g. by a model-written tool, cannot exceed the limits:
    total_cap 1.0 acts as 0.03, cap_share 0.5 as 0.1, min_objects 2 as 10, by="regime" as pooled (threshold off)."""
    from rsi.core import addon_tree
    addon_tree.REGIME_ALLOWED = False
    try:
        data, _ = _arrived(offset=-40.0)
        ts = parent("C").meta["target_scale"]
        lr = parent("C").meta["learning_rate"] * 1e-3
        plan = TrainPlan(tool="lib_any", params={}, epochs=1, learning_rate=lr, seed=3,
                         freeze=("w1", "b1", "w2", "branch", "calib"),
                         post=[{"op": "output_shift", "step": 1.0, "total_cap": 1.0, "cap_share": 0.5,
                                "min_objects": 2, "by": "regime"}])
        rec = _record(train(parent("C"), data, plan))
        assert rec["applied"] and "by" not in rec and rec["where"] == "output bias b2"     # estimated pooled
        assert rec["total_limit"] == pytest.approx(0.03 * ts, abs=1e-5) and rec["delta_limit"] == pytest.approx(0.1 * ts)
        assert rec["delta"] == pytest.approx(-0.03 * ts, abs=1e-5)
        assert rec["limits"] == ["total_cap 1.0 cut to 0.03", "cap_share 0.5 cut to 0.1", "min_objects 2 raised to 10",
                                 "by regime needs threshold tree_shift_by_regime; estimated pooled"]
        inside = _record(train(parent("C"), data, _shift_plan(total_cap=0.03)))
        assert "limits" not in inside and inside["delta"] == rec["delta"]      # inside the limits: no note, same shift
    finally:
        addon_tree.REGIME_ALLOWED = None
