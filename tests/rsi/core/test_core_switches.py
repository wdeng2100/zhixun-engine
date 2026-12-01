"""rsi-4 core switches: own Adam step counters, cosine learning rate, tail weight averaging."""
import numpy as np
import pytest

from rsi.core import BranchSpec, TrainPlan, export, load_model, train
from rsi.core.training import cosine_rate

from core_helpers import assert_states_equal, parent, rows

LR = 0.01


def _one_step(package, n=64, **fields):
    """A plan with exactly one Adam step per epoch (batch = all rows)."""
    return TrainPlan(tool="switch", params={}, epochs=fields.pop("epochs", 1), learning_rate=LR, batch_size=n, **fields)


def _branch(**extra):
    return BranchSpec(hidden=4, weight_decay=0.0, **extra)


def test_new_branch_and_calibration_first_step_is_standard_adam():
    base = parent("B")
    assert base.meta["steps"] > 100
    data = rows("B", limit=64, seed=1)
    on = train(base, data, _one_step("B", branch=_branch(), calibration="monotone", own_adam_steps=True)).state
    off = train(base, data, _one_step("B", branch=_branch(), calibration="monotone")).state
    assert on.extension["spec"]["adam_steps"] == {"branch": 1, "calib": 1}
    assert "adam_steps" not in off.extension["spec"]
    for name in ("branch_b2", "branch_w2", "calib_offset", "calib_logslope"):
        delta_on = np.abs(on.extension["params"][name])   # all start at 0
        delta_off = np.abs(off.extension["params"][name])
        moved = delta_on > 0
        assert moved.any()
        # step 1 of standard Adam moves every entry by lr * |g| / (|g| + eps) <= lr
        assert np.all(delta_on <= LR * (1 + 1e-12))
        assert np.max(delta_on) > LR * (1 - 1e-4)
        # the shared counter of a mature parent amplifies the first step (about 2.4x at 826 steps)
        assert np.max(delta_off) > 2 * LR
    # the trunk keeps the official shared counter: identical update
    for key in ("w1", "b1", "w2", "b2"):
        np.testing.assert_array_equal(on.trunk[key], off.trunk[key])
        np.testing.assert_array_equal(on.adam_second[key], off.adam_second[key])


def test_counter_survives_export_and_restore(tmp_path):
    base = parent("B")
    data = rows("B", limit=64, seed=2)
    plan = _one_step("B", branch=_branch(), own_adam_steps=True)
    first = train(base, data, plan)
    export(first, tmp_path / "round1", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    restored = load_model(tmp_path / "round1")
    assert restored.extension["spec"]["adam_steps"] == {"branch": 1}
    # a later round continues the stored counter even without the switch, matching one uninterrupted run
    chained = train(restored, data, _one_step("B", branch=_branch())).state
    whole = train(base, data, _one_step("B", epochs=2, branch=_branch(), own_adam_steps=True)).state
    assert chained.extension["spec"]["adam_steps"] == {"branch": 2}
    assert_states_equal(chained, whole)
    for group in ("params", "adam_first", "adam_second"):
        for name, value in whole.extension[group].items():
            np.testing.assert_array_equal(chained.extension[group][name], value)


def test_frozen_branch_counter_does_not_advance():
    base = parent("B")
    data = rows("B", limit=64, seed=3)
    first = train(base, data, _one_step("B", branch=_branch(), own_adam_steps=True)).state
    frozen = train(first, data, _one_step("B", freeze=("branch",))).state
    assert frozen.extension["spec"]["adam_steps"] == {"branch": 1}


def test_widened_units_own_count_and_debiased_handoff():
    base = parent("A")
    old = base.meta["hidden"]
    data = rows("A", limit=64, seed=4)
    on = train(base, data, _one_step("A", widen=4, own_adam_steps=True)).state
    off = train(base, data, _one_step("A", widen=4)).state
    new_on, new_off = np.abs(on.trunk["w2"][old:]), np.abs(off.trunk["w2"][old:])   # start at 0
    assert np.all(new_on <= LR * (1 + 1e-12)) and np.max(new_on) > LR * (1 - 1e-4)
    # the shared counter scales the first step by 0.1 / bias1(S) / sqrt(0.001 / bias2(S)) (S = parent steps + 1)
    s1 = base.meta["steps"] + 1
    factor = 0.1 / (1 - .9 ** s1) / np.sqrt(0.001 / (1 - .999 ** s1))
    assert abs(factor - 1) > 0.05
    np.testing.assert_allclose(np.max(new_off), factor * np.max(new_on), rtol=1e-4)
    # old units: shared counter, identical update
    np.testing.assert_array_equal(on.trunk["w2"][:old], off.trunk["w2"][:old])
    np.testing.assert_array_equal(on.adam_first["w1"][:, :old], off.adam_first["w1"][:, :old])
    # the stored moments of new units are rescaled so that the shared correction reads them debiased
    steps = on.meta["steps"]
    r1 = (1 - .9 ** steps) / (1 - .9)
    r2 = (1 - .999 ** steps) / (1 - .999)
    np.testing.assert_allclose(on.adam_first["w2"][old:], off.adam_first["w2"][old:] * r1, rtol=1e-12)
    np.testing.assert_allclose(on.adam_second["w2"][old:], off.adam_second["w2"][old:] * r2, rtol=1e-12)
    assert on.extension is None   # stays in the official checkpoint format


def test_cosine_schedule_equals_chained_constant_rates():
    base = parent("B")
    data = rows("B", limit=64, seed=5)
    epochs, floor = 4, 0.05
    trained = train(base, data, _one_step("B", epochs=epochs, lr_schedule="cosine", lr_floor=floor))
    state = base
    for step in range(epochs):
        rate = cosine_rate(LR, step, epochs, floor)
        state = train(state, data, TrainPlan(tool="switch", params={}, epochs=1, learning_rate=rate, batch_size=64)).state
    assert_states_equal(trained.state, state)
    assert trained.state.meta == state.meta
    lrs = [r["lr_last"] for r in trained.history if "epoch" in r]
    assert lrs == [cosine_rate(LR, t, epochs, floor) for t in range(epochs)]
    assert lrs[0] == LR and lrs[-1] < LR / 2
    assert cosine_rate(LR, 0, 1, floor) == LR and cosine_rate(LR, 3, 4, 1.0) == LR


def test_tail_average_is_mean_of_tail_snapshots():
    base = parent("B")
    data = rows("B", limit=64, seed=6)
    epochs = 4
    averaged = train(base, data, _one_step("B", epochs=epochs, weight_average="tail")).state
    snapshots, state = [], base
    for _ in range(epochs):
        state = train(state, data, _one_step("B")).state
        snapshots.append(state)
    tail = snapshots[epochs // 2:]
    for key in ("w1", "b1", "w2", "b2"):
        np.testing.assert_allclose(averaged.trunk[key], np.mean([s.trunk[key] for s in tail], axis=0), rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(averaged.adam_first[key], state.adam_first[key])
        np.testing.assert_array_equal(averaged.adam_second[key], state.adam_second[key])
    assert averaged.meta == state.meta
    assert not np.array_equal(averaged.trunk["w1"], state.trunk["w1"])


def test_switch_values_are_checked():
    base = parent("B")
    data = rows("B", limit=16, seed=7)
    for bad in ({"lr_schedule": "step"}, {"weight_average": "ema"}, {"lr_floor": 2.0}, {"own_adam_steps": 1}):
        with pytest.raises(ValueError):
            train(base, data, TrainPlan(tool="x", params={}, epochs=1, **bad))
    with pytest.raises(ValueError):
        train(base, data, TrainPlan(tool="x", params={}, epochs=1, post=[{"op": "interpolate", "select": "val"}]))
