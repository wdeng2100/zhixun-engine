"""R3: training-side statistics and gradients come from training rows only."""
from dataclasses import replace

import numpy as np

from rsi.core import BranchSpec, TrainPlan, train

from core_helpers import assert_states_equal, few_level_columns, parent, rows, skewed_columns, with_new_rows


def _marked(val):
    """Append marker rows with extreme values and a distinctive target to the validation set."""
    marker_x = np.full((5, val.x.shape[1]), 1e7)
    marker_y = np.full(5, val.y.max() if val.y.dtype.kind == "i" else 1e6, dtype=val.y.dtype)
    return replace(val, x=np.vstack([val.x, marker_x]), y=np.concatenate([val.y, marker_y]),
                   ids=val.ids + [f"marker-{i}" for i in range(5)], new=np.concatenate([val.new, np.ones(5, bool)]),
                   group=np.concatenate([val.group, np.full(5, 9)]))


def _plan(data, regression):
    return TrainPlan(tool="boundary", params={}, epochs=2, learning_rate=0.01, l2sp=0.1,
                     calibration="monotone" if regression else None,
                     branch=BranchSpec(hidden=4, novelty_gate=True, derived=["arcsinh", "square"],
                                       derived_columns=skewed_columns(data), regime_columns=few_level_columns(data)),
                     post=[] if regression else [{"op": "solve_output", "ridge": 1e-2}])


def test_validation_markers_never_reach_training():
    for package in ("A", "B"):
        base = parent(package)
        regression = base.meta["task"] == "regression"
        data = with_new_rows(rows(package, limit=500, seed=8))
        val = rows(package, "validation", limit=200, seed=9)
        clean = train(base, data, _plan(data, regression), val=val).state
        marked = train(base, data, _plan(data, regression), val=_marked(val)).state
        alone = train(base, data, _plan(data, regression)).state
        assert_states_equal(clean, marked)
        assert_states_equal(clean, alone)
        fixed = clean.extension["fixed"]
        np.testing.assert_allclose(fixed["branch_mean"], data.x.mean(axis=0))
        np.testing.assert_allclose(fixed["branch_old_mean"], data.x[~data.new].mean(axis=0))
        cols = clean.extension["spec"]["branch"]["derived_columns"]
        expected_c = np.median(np.abs(data.x[:, cols]), axis=0)
        np.testing.assert_allclose(fixed["branch_columns_c"][expected_c > 0], expected_c[expected_c > 0])
        np.testing.assert_array_equal(clean.mean, base.mean)
        np.testing.assert_array_equal(clean.scale, base.scale)


def test_holdout_statistics_use_fit_rows_only():
    base = parent("B")
    data = rows("B", limit=400, seed=10)
    plan = TrainPlan(tool="holdout", params={}, epochs=3, branch=BranchSpec(hidden=3),
                     early_stop={"source": "holdout", "fraction": 0.25, "patience": 1})
    trained = train(base, data, plan, val=_marked(rows("B", "validation", limit=100)))
    mean = trained.state.extension["fixed"]["branch_mean"]
    order = np.random.default_rng(np.random.SeedSequence([base.meta["seed"], base.meta["steps"], 1])).permutation(400)
    fit = np.sort(order[100:])
    np.testing.assert_allclose(mean, data.x[fit].mean(axis=0))
    assert not np.allclose(mean, data.x.mean(axis=0))
    selection = [r for r in trained.history if "selected_epoch" in r]
    assert selection and selection[0]["selected_by"] == "holdout"


def test_interpolate_on_training_holdout_ignores_validation():
    for package in ("A", "B"):
        base = parent(package)
        data = with_new_rows(rows(package, limit=300, seed=11))
        val = rows(package, "validation", limit=150, seed=12)
        plan = TrainPlan(tool="interpolate", params={}, epochs=2, learning_rate=0.01,
                         post=[{"op": "interpolate", "alphas": [0.25, 0.5, 1.0], "select": "holdout"}])
        clean = train(base, data, plan, val=val)
        marked = train(base, data, plan, val=_marked(val)).state
        alone = train(base, data, plan).state
        assert_states_equal(clean.state, marked)
        assert_states_equal(clean.state, alone)
        record = [r for r in clean.history if r.get("post") == "interpolate"][0]
        assert record["selected_by"] == "holdout" and record["refit"] and record["holdout_rows"] == 60
        # the default still selects on validation when it is given
        default = train(base, data, replace(plan, post=[{"op": "interpolate", "alphas": [0.25, 0.5, 1.0]}]), val=val)
        assert [r for r in default.history if r.get("post") == "interpolate"][0]["selected_by"] == "validation"
