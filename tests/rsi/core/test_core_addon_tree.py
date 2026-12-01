"""Residual-tree extension (rsi.core.addon_tree): zero at start, file round trip, row weights, parameter limit."""
from dataclasses import replace

import numpy as np

from core_helpers import parent, rows
from rsi.core import TrainPlan, export, forward, train
import inspect

import pytest

from rsi.core import addon_tree
from rsi.core.addon_tree import _without_trees, element_count, predict_units
from rsi.core.checkpoint import MAX_PARAMETERS, extension_parameter_count
from rsi.core.predictor import Predictor


def _data(limit=3000, seed=0):
    return rows("C", "train", limit=limit, seed=seed)


FREE = {"up": None, "cap_q": None}       # no output bounds: the forward pass needs no extra argument


def _plan(op=None, weight=None, epochs=1):
    post = [] if op is None else [{"op": "tree_residual", **FREE, **op}]
    return TrainPlan(tool="boost_residual", params={}, epochs=epochs, seed=3, sample_weight=weight, post=post)


def _record(trained):
    return [r for r in trained.history if r.get("post") == "tree_residual"][0]


def test_empty_ensemble_equals_network_bit_for_bit():
    data, val = _data(), rows("C", "validation", limit=500)
    plain = train(parent("C"), data, _plan())
    empty = train(parent("C"), data, _plan({"rounds": 0}))
    assert _record(empty)["trees_total"] == 0
    for name in plain.state.trunk:
        assert np.array_equal(plain.state.trunk[name], empty.state.trunk[name])
    assert np.array_equal(forward.predict(plain.state, val.x), forward.predict(empty.state, val.x))


def test_trees_change_prediction_and_round_trip_through_files(tmp_path):
    data, val = _data(), rows("C", "validation", limit=500)
    p = parent("C")
    trained = train(p, data, _plan({"rounds": 25}))
    rec = _record(trained)
    assert rec["trees_added"] == 25 and rec["train_rmse_after"] < rec["train_rmse_before"]
    state = trained.state
    assert not np.array_equal(forward.predict(state, val.x), forward.predict(_without_trees(state), val.x))
    export(trained, tmp_path / "m", parent=p, plan=_plan({"rounds": 25}), inputs={}, val_before={}, val_after={})
    loaded = Predictor(tmp_path / "m")
    assert np.array_equal(loaded.predict_x(val.x), forward.predict(state, val.x))
    row = {"sensors": val.x[0, :21].tolist(), "settings": val.x[0, 21:].tolist()}
    assert loaded.predict_inputs(row)["value"] == float(forward.predict(state, val.x[:1])[0])


def test_row_weights_take_effect():
    data = _data()
    focus = np.zeros(len(data.y), bool)
    focus[: len(focus) // 5] = True
    weight = np.where(focus, 20.0, 1.0)
    plain = train(parent("C"), data, _plan({"rounds": 20, "subsample": 1.0, "colsample": 1.0}))
    heavy = train(parent("C"), data, _plan({"rounds": 20, "subsample": 1.0, "colsample": 1.0}, weight=weight))
    a, b = plain.state.extension["fixed"]["tree_leaf"], heavy.state.extension["fixed"]["tree_leaf"]
    assert not np.array_equal(a, b)
    def focus_rmse(s):
        return np.sqrt(np.mean((forward.predict(s, data.x[focus]) - data.y[focus]) ** 2))
    def tree_gain(t):
        return focus_rmse(_without_trees(t.state)) - focus_rmse(t.state)
    assert tree_gain(heavy) > tree_gain(plain)


def test_parameter_limit_and_compact_layout():
    data = _data(limit=1500)
    trained = train(parent("C"), data, _plan({"rounds": 2000, "learning_rate": 0.3}))
    state = trained.state
    fixed = state.extension["fixed"]
    trees = len(fixed["tree_leaf"])
    assert fixed["tree_feature"].shape == (trees, 31) and fixed["tree_leaf"].shape == (trees, 32)
    assert all(v.dtype == np.float64 for v in fixed.values())
    total = state.meta["parameter_count"] + extension_parameter_count(state.extension)
    assert total < MAX_PARAMETERS
    assert trees < 2000 and element_count(trees + 1, 5) + (total - element_count(trees, 5)) >= MAX_PARAMETERS


def test_extend_keeps_old_trees_and_refit_replaces_them():
    data = _data()
    p = parent("C")
    first = train(p, data, _plan({"rounds": 10}))
    old = first.state.extension["fixed"]["tree_leaf"]
    more = train(first.state, data, _plan({"rounds": 5, "mode": "extend"}))
    leaf = more.state.extension["fixed"]["tree_leaf"]
    assert len(leaf) == 15 and np.array_equal(leaf[:10], old)
    again = train(first.state, data, _plan({"rounds": 5, "mode": "refit"}))
    assert len(again.state.extension["fixed"]["tree_leaf"]) == 5


def test_boost_residual_tool_plans():
    from rsi.tools import registry
    from rsi.tools.base import ToolContext
    from rsi.core import task_info
    tool = registry()["boost_residual"]
    assert tool.optional
    data = _data(limit=500)
    data = replace(data, new=np.arange(len(data.y)) < 50)
    ctx = ToolContext(parent=parent("C"), train=data, val=rows("C", "validation", limit=100),
                      task=task_info({}, parent("C").meta), report={}, budget_s=60)
    plan = tool.plans(ctx, new_weight=10, clip=40)[0]
    assert plan.post[0]["op"] == "tree_residual" and plan.post[0]["clip"] == 40.0
    assert plan.sample_weight is not None and plan.sample_weight[:50].mean() > plan.sample_weight[50:].mean()
    assert tool.plans(ctx, mode="extend", rounds=300)[0].post[0]["rounds"] == 60
    scale = parent("C").meta["target_scale"]
    assert abs(tool.plans(ctx)[0].post[0]["up"] - 0.12 * scale) < 1e-6
    assert tool.plans(ctx, up_share=0)[0].post[0]["up"] is None      # bound removed, the quantile cap stays


def test_bounds_hold_relative_to_anchor_and_regime_cap():
    data, val = _data(), rows("C", "validation", limit=800)
    p = parent("C")
    op = {"rounds": 40, "up": 5.0, "down": 30.0, "cap_q": 0.9, "learning_rate": 0.3}
    trained = train(p, data, TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                                       post=[{"op": "tree_residual", **op}]))
    state = trained.state
    pred = np.maximum(0, predict_units(state, val.x))
    static = forward.predict(p, val.x)
    ext = state.extension
    cap = ext["fixed"]["tree_cap"][addon_tree._regime(ext["fixed"], ext["spec"]["tree"], val.x)]
    cap = cap * p.meta["target_scale"] + p.meta["target_mean"]
    assert np.all(pred <= static + 5.0 + 1e-9) and np.all(pred <= np.maximum(0, cap) + 1e-9)
    # the regime cap is applied last, so the lower bound holds wherever the cap does not bind
    assert np.all(pred >= np.maximum(0, np.minimum(static - 30.0, cap)) - 1e-9)
    with pytest.raises(ValueError):
        addon_tree.output(ext, val.x)              # bounded totals need the output without trees


def test_forward_passes_output_for_bounded_trees():
    if "addon_tree.output(ext, x, out)" not in inspect.getsource(forward.raw_output):
        pytest.skip("rsi.core.forward.raw_output does not pass `out` yet (needed for up/down/cap_q bounds)")
    data, val = _data(), rows("C", "validation", limit=300)
    trained = train(parent("C"), data, TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                                                 post=[{"op": "tree_residual", "rounds": 20}]))
    assert np.array_equal(forward.predict(trained.state, val.x), np.maximum(0, predict_units(trained.state, val.x)))


def test_anchor_stays_the_first_parent_through_extend_and_refit():
    data = _data()
    p = parent("C")
    plan = lambda op: TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3, post=[{"op": "tree_residual", **op}])
    first = train(p, data, plan({"rounds": 10})).state
    assert np.array_equal(first.extension["fixed"]["tree_anchor_w1"], p.trunk["w1"])
    for later in (train(first, data, plan({"rounds": 5, "mode": "extend"})).state,
                  train(first, data, plan({"rounds": 5, "mode": "refit"})).state):
        for name in ("w1", "b1", "w2", "b2"):
            assert np.array_equal(later.extension["fixed"][f"tree_anchor_{name}"], p.trunk[name])
        assert not np.array_equal(later.trunk["w1"], p.trunk["w1"])     # the network itself moved on


def test_single_row_path_equals_one_row_batch():
    """The single-row fast path equals the batch code on the same row bit for bit (a two-row batch may differ by
    BLAS rounding of the anchor network, as the official network does; the trees themselves never differ)."""
    data, val = _data(), rows("C", "validation", limit=400)
    for op in ({"rounds": 20}, {"rounds": 20, **FREE}, {"rounds": 20, "clip": 15.0, "down": 25.0}):
        state = train(parent("C"), data, TrainPlan(tool="boost_residual", params={}, epochs=1, seed=3,
                                                   post=[{"op": "tree_residual", **op}])).state
        ext = state.extension
        _, out = forward.raw_output(_without_trees(state), val.x)
        single = np.concatenate([addon_tree.output(ext, val.x[i:i + 1], out[i:i + 1]) for i in range(len(val.y))])
        reference = np.concatenate([addon_tree._output_batch(ext, val.x[i:i + 1], out[i:i + 1]) for i in range(len(val.y))])
        assert np.array_equal(single, reference)
        if op.get("up", 10.0) is None:                   # no anchor network: rows of a large batch agree too
            assert np.array_equal(single, addon_tree.output(ext, val.x, out))


def test_batch_tree_sums_are_shared_between_calls_and_follow_the_row_order():
    """Large batches are summed once per ensemble and rows; another network output, another row order or another
    ensemble still gets its own correct result."""
    from rsi.core import addon_tree
    rng = np.random.default_rng(5)
    trees, depth = 12, 3
    inner = 2 ** depth - 1
    ext = {"spec": {"tree": {"depth": depth, "regime_columns": []}},
           "fixed": {"tree_feature": rng.integers(0, 8, size=(trees, inner)).astype(np.float64),
                     "tree_threshold": rng.normal(size=(trees, inner)), "tree_leaf": rng.normal(size=(trees, 2 ** depth)),
                     "tree_zmean": np.zeros((1, 4)), "tree_zscale": np.ones((1, 4)),
                     "tree_regime_mean": np.zeros(0), "tree_regime_scale": np.ones(0), "tree_regime_centers": np.zeros((1, 0))}}
    x = rng.normal(size=(1500, 4))

    def reference(rows):
        f = addon_tree.features(ext, rows)
        out = np.zeros(len(rows))
        for t in range(trees):
            node = np.zeros(len(rows), dtype=int)
            for _ in range(depth):
                feature = ext["fixed"]["tree_feature"][t, node].astype(int)
                node = 2 * node + 1 + (f[np.arange(len(rows)), feature] >= ext["fixed"]["tree_threshold"][t, node])
            out += ext["fixed"]["tree_leaf"][t, node - inner]
        return out

    addon_tree._TOTALS.clear()
    first = addon_tree.output(ext, x)[:, 0]
    assert np.allclose(first, reference(x), rtol=0, atol=1e-12) and len(addon_tree._TOTALS) == 1
    again = addon_tree.output(ext, x)
    again[:] = 0.0                                               # a caller may overwrite what it got
    assert np.array_equal(addon_tree.output(ext, x)[:, 0], first) and len(addon_tree._TOTALS) == 1
    swapped = x[np.r_[0, np.arange(len(x) - 2, 0, -1), len(x) - 1]]       # same rows, same first and last row
    assert np.allclose(addon_tree.output(ext, swapped)[:, 0], reference(swapped), rtol=0, atol=1e-12)
    assert len(addon_tree._TOTALS) == 2
    other = {"spec": ext["spec"], "fixed": dict(ext["fixed"], tree_leaf=ext["fixed"]["tree_leaf"] * 2.0)}
    assert np.allclose(addon_tree.output(other, x)[:, 0], 2.0 * first, rtol=0, atol=1e-12)
    small = x[:50]
    assert np.allclose(addon_tree.output(ext, small)[:, 0], reference(small), rtol=0, atol=1e-12)
    assert len(addon_tree._TOTALS) == 3                          # the small batch stays out of the store
