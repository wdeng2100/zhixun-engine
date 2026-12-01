"""Large-batch residual-tree predictions stay correct across similar inputs and checkpoints."""
import copy

import numpy as np
import pytest

from rsi.core import addon_tree


def _stump():
    return {
        "spec": {"tree": {"depth": 1, "regime_columns": [0]}},
        "fixed": {
            "tree_feature": np.array([[0.]]), "tree_threshold": np.array([[0.]]),
            "tree_leaf": np.array([[-3., 7.]]),
            "tree_zmean": np.array([[0., 0.], [5., 5.]]), "tree_zscale": np.ones((2, 2)),
            "tree_regime_mean": np.zeros(1), "tree_regime_scale": np.ones(1),
            "tree_regime_centers": np.array([[1.], [-1.]]),
        },
    }


@pytest.mark.parametrize("change", ["input", "leaf", "center", "column"])
def test_equal_sums_cannot_reuse_stale_predictions(change, monkeypatch):
    monkeypatch.setattr(addon_tree, "_TOTALS", {})
    ext = _stump()
    x = np.tile([1., -1.], (addon_tree.TOTALS_MIN_ROWS, 1))
    assert np.all(addon_tree.output(ext, x) == 7.)
    if change == "input":
        x = x[:, ::-1]
    elif change == "leaf":
        ext["fixed"]["tree_leaf"][:] = [7., -3.]
    elif change == "center":
        ext["fixed"]["tree_regime_centers"][:] = [[-1.], [1.]]
    else:
        ext["spec"]["tree"]["regime_columns"] = [1]
    assert np.all(addon_tree.output(ext, x) == -3.)


def test_same_contents_reuse_one_result_and_cache_stays_bounded(monkeypatch):
    monkeypatch.setattr(addon_tree, "_TOTALS", {})
    ext = _stump()
    x = np.tile([1., -1.], (addon_tree.TOTALS_MIN_ROWS, 1))
    first = addon_tree._batch_total(ext, x)
    assert addon_tree._batch_total(copy.deepcopy(ext), np.asfortranarray(x)) is first
    for shift in range(1, addon_tree.TOTALS_KEEP + 1):
        addon_tree.output(ext, x + shift)
    assert len(addon_tree._TOTALS) == addon_tree.TOTALS_KEEP
    assert addon_tree._batch_total(ext, x) is not first
