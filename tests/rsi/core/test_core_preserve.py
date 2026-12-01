"""Output-preserving structure changes and weight-space identities."""
import numpy as np
import pytest

from rsi.core import BranchSpec, TrainPlan, train
from rsi.core import forward
from rsi.core.weights import add_branch, add_calibration, average, interpolate, widen

from core_helpers import assert_states_equal, few_level_columns, parent, rows, skewed_columns, with_new_rows


@pytest.mark.parametrize("package", ["A", "B", "C"])
def test_add_branch_and_widen_preserve_output(package):
    base = parent(package)
    data = with_new_rows(rows(package, limit=800, seed=4))
    val = rows(package, "validation", limit=300, seed=5)
    reference = forward.model_output(base, val.x)
    spec = BranchSpec(hidden=7, novelty_gate=True, derived=["arcsinh", "square"], derived_columns=skewed_columns(data),
                      regime_columns=few_level_columns(data), seed=1)
    branched = add_branch(base, spec, data)
    np.testing.assert_array_equal(branched.extension["params"]["branch_w2"], 0)
    np.testing.assert_array_equal(branched.extension["params"]["branch_b2"], 0)
    np.testing.assert_allclose(forward.model_output(branched, val.x), reference, rtol=0, atol=0)
    wide = widen(branched, 6, seed=2)
    assert wide.meta["hidden"] == base.meta["hidden"] + 6
    assert wide.meta["parameter_count"] == sum(v.size for v in wide.trunk.values())
    np.testing.assert_array_equal(wide.adam_first["w1"][:, -6:], 0)
    np.testing.assert_array_equal(wide.adam_second["w2"][-6:], 0)
    np.testing.assert_allclose(forward.model_output(wide, val.x), reference, rtol=0, atol=1e-13)
    for name in branched.extension["params"]:
        np.testing.assert_array_equal(branched.extension["adam_first"][name], 0)
        np.testing.assert_array_equal(branched.extension["adam_second"][name], 0)
    if base.meta["task"] == "regression":
        calibrated = add_calibration(wide, data)
        np.testing.assert_allclose(forward.model_output(calibrated, val.x), reference, rtol=0, atol=1e-12)


def test_zero_step_branch_output_matches_parent_predictions():
    base = parent("B")
    data = rows("B", limit=500)
    branched = add_branch(base, BranchSpec(hidden=3), data)
    np.testing.assert_array_equal(forward.predict(branched, data.x), forward.predict(base, data.x))


def test_interpolate_and_average_identities():
    base = parent("A")
    data = rows("A")
    a = train(base, data, TrainPlan(tool="plain", params={}, epochs=1)).state
    b = train(a, data, TrainPlan(tool="plain", params={}, epochs=2, learning_rate=0.01)).state
    assert_states_equal(interpolate(a, b, 0.0), a)
    assert interpolate(a, b, 0.0).meta == a.meta
    assert_states_equal(interpolate(a, b, 1.0), b, rtol=0, atol=1e-15)
    middle = interpolate(a, b, 0.5)
    np.testing.assert_allclose(middle.trunk["w1"], 0.5 * (a.trunk["w1"] + b.trunk["w1"]))
    assert middle.meta["steps"] == b.meta["steps"]
    avg = average([a, b])
    np.testing.assert_allclose(avg.trunk["w2"], middle.trunk["w2"], rtol=1e-15, atol=1e-15)
    assert_states_equal(average([a]), a)


def test_interpolate_rejects_mismatched_structures():
    base = parent("B")
    with pytest.raises(ValueError):
        interpolate(base, widen(base, 2, seed=0), 0.5)
