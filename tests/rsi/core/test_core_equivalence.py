"""Plain plan (all tools off) reproduces the official NumPy Model.fit step by step."""
import numpy as np
import pytest

from rsi.core import TrainPlan, train
from rsi.core.checkpoint import PARAMETERS

from core_helpers import OFFICIAL, PACKAGES, official_module, parent, rows

EPOCHS = {"A": 4, "B": 3, "C": 2}


def _relative(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("package", PACKAGES)
def test_plain_matches_official_fit(package):
    data = rows(package)
    official = official_module(package).Model.load(OFFICIAL / package / "checkpoint.npz")
    losses = official.fit(data.x, data.y, EPOCHS[package])
    trained = train(parent(package), data, TrainPlan(tool="plain", params={}, epochs=EPOCHS[package]))
    state = trained.state
    for name in PARAMETERS:
        assert _relative(state.trunk[name], official.params[name]) < 1e-9, name
        assert _relative(state.adam_first[name], official.first[name]) < 1e-9, name
        assert _relative(state.adam_second[name], official.second[name]) < 1e-9, name
    assert state.meta["steps"] == official.meta["steps"]
    assert state.meta["epochs"] == official.meta["epochs"]
    assert trained.steps_added == official.meta["steps"] - parent(package).meta["steps"]
    np.testing.assert_allclose([r["loss"] for r in trained.history if "epoch" in r], losses, rtol=1e-9)
    np.testing.assert_array_equal(state.mean, official.mean)
    np.testing.assert_array_equal(state.scale, official.scale)


@pytest.mark.parametrize("package", ["A", "B"])
def test_split_runs_equal_continuous_run(package):
    data = rows(package)
    once = train(parent(package), data, TrainPlan(tool="plain", params={}, epochs=2)).state
    first = train(parent(package), data, TrainPlan(tool="plain", params={}, epochs=1)).state
    second = train(first, data, TrainPlan(tool="plain", params={}, epochs=1)).state
    for name in PARAMETERS:
        np.testing.assert_allclose(second.trunk[name], once.trunk[name], rtol=1e-12, atol=1e-15)
    assert second.meta["steps"] == once.meta["steps"]


def test_official_and_core_load_rows_agree():
    data_module_path = OFFICIAL / "B" / "baselines" / "data.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("official_data_B", data_module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    official = module.read_dataset(OFFICIAL / "B" / "public" / "validation.jsonl", "regression", [], parent("B").meta["paths"])
    ours = rows("B", "validation")
    np.testing.assert_array_equal(official["x"], ours.x)
    np.testing.assert_array_equal(official["y"], ours.y)
    assert official["ids"] == ours.ids
