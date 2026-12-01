"""Continuation targets subtract the tree contribution of the current parent."""
import copy

import numpy as np

from rsi.core.training import _Network
from rsi.core.types import Dataset, ModelState, TrainPlan


def _fixture():
    n = 1024
    x = np.full((n, 2), 2.)
    data = Dataset(x, np.full(n, 20.), [str(i) for i in range(n)], np.zeros(n, bool), np.zeros(n, int), "train")
    trunk = {"w1": np.zeros((2, 1)), "b1": np.zeros(1), "w2": np.zeros((1, 1)), "b2": np.ones(1)}
    fixed = {"tree_feature": np.array([[0.]]), "tree_threshold": np.array([[0.]]),
             "tree_leaf": np.array([[0., 7.]]), "tree_zmean": np.zeros((1, 2)), "tree_zscale": np.ones((1, 2)),
             "tree_anchor_mean": np.zeros(2), "tree_anchor_scale": np.ones(2),
             "tree_anchor_w1": trunk["w1"], "tree_anchor_b1": trunk["b1"],
             "tree_anchor_w2": trunk["w2"], "tree_anchor_b2": np.array([3.])}
    ext = {"spec": {"tree": {"depth": 1, "zero_units": 0.}}, "fixed": fixed,
           "params": {}, "adam_first": {}, "adam_second": {}}
    moments = {key: np.zeros_like(value) for key, value in trunk.items()}
    state = ModelState(trunk, moments, copy.deepcopy(moments), np.zeros(2), np.ones(2),
                       {"paths": ["a", "b"], "task": "regression", "target_mean": 0., "target_scale": 1.}, ext, {})
    return state, data


def test_training_target_switches_with_guard_anchor_and_upper_bound():
    state, data = _fixture()
    spec = state.extension["spec"]["tree"]
    plan = TrainPlan("plain", {})

    def target():
        return _Network(state, data, plan).target.numpy()

    assert np.all(target() == 13.)          # original label 20 minus tree contribution 7
    spec["support_limit"] = .25
    assert np.all(target() == 18.)          # fully guarded output 3 minus trunk output 1
    state.extension["fixed"]["tree_anchor_b2"][:] = 4.
    assert np.all(target() == 17.)
    del spec["support_limit"]
    spec["up_units"] = 1.
    assert np.all(target() == 16.)          # total capped at anchor 4 plus 1; contribution is 4
    del spec["up_units"]
    assert np.all(target() == 13.)
    assert np.all(target() == 13.)


def test_guarded_training_target_uses_current_branch_output():
    state, data = _fixture()
    ext = state.extension
    ext["spec"]["tree"]["support_limit"] = .25
    ext["spec"]["branch"] = {"weight_decay": 0., "derived": []}
    ext["fixed"].update(branch_mean=np.zeros(2), branch_scale=np.ones(2))
    ext["params"] = {"branch_w1": np.zeros((2, 1)), "branch_w2": np.zeros((1, 1)),
                     "branch_b1": np.zeros(1), "branch_b2": np.zeros(1)}
    for group in ("adam_first", "adam_second"):
        ext[group] = {name: np.zeros_like(value) for name, value in ext["params"].items()}
    for bias in (0., 1., 0.):
        ext["params"]["branch_b2"][:] = bias
        net = _Network(state, data, TrainPlan("plain", {}))
        # Guarded prediction 3, current trunk plus branch 1 + bias.
        assert np.all(net.target.numpy() == 18. + bias)
