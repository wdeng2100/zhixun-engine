"""NumPy Predictor and PyTorch forward agree on every structural variant; exported files load officially."""
import numpy as np
import pytest
import torch

from rsi.core import Predictor, TrainPlan, export, train
from rsi.core import forward
from rsi.core.training import _Network

from core_helpers import OFFICIAL, official_module, parent, rows, variant_plans, with_new_rows

CASES = [(p, v) for p in ("A", "B") for v in ("trunk", "widen", "branch", "gate", "all")] + [("B", "calibration")]


@pytest.fixture(scope="module")
def trained_variants(tmp_path_factory):
    results = {}
    for package in ("A", "B"):
        data = with_new_rows(rows(package, limit=600, seed=1))
        for name, plan in variant_plans(package, data).items():
            trained = train(parent(package), data, plan)
            out = tmp_path_factory.mktemp(f"{package}_{name}")
            export(trained, out, parent=parent(package), plan=plan, inputs={}, val_before={}, val_after={})
            results[(package, name)] = (trained, out, plan)
    return results


@pytest.mark.parametrize("package,variant", CASES)
def test_numpy_and_torch_forward_agree(trained_variants, package, variant):
    trained, out, plan = trained_variants[(package, variant)]
    state = trained.state
    val = rows(package, "validation", limit=300, seed=2)
    net = _Network(state, val, TrainPlan(tool="check", params={}))
    with torch.no_grad():
        torch_out = net.output(net.values, torch.arange(len(val.y))).numpy()
    np.testing.assert_allclose(forward.model_output(state, val.x), torch_out, rtol=1e-12, atol=1e-12)
    predictor = Predictor(out)
    np.testing.assert_allclose(predictor.predict_x(val.x), forward.predict(state, val.x), rtol=1e-12, atol=1e-12)
    if state.extension is not None and state.extension["spec"].get("branch"):
        assert np.any(state.extension["params"]["branch_w2"] != 0), "branch output layer should have trained"


@pytest.mark.parametrize("package,variant", CASES)
def test_exported_checkpoint_loads_in_official_model(trained_variants, package, variant):
    trained, out, _ = trained_variants[(package, variant)]
    official = official_module(package).Model.load(out / "checkpoint.npz")
    assert official.meta["steps"] == trained.state.meta["steps"]
    assert official.meta["hidden"] == trained.state.meta["hidden"]
    np.testing.assert_array_equal(official.mean, parent(package).mean)
    np.testing.assert_array_equal(official.scale, parent(package).scale)
    names = sorted(p.name for p in out.iterdir())
    expected = {"checkpoint.npz", "training.json", "history.jsonl"}
    assert expected <= set(names)
    assert ("extension.npz" in names) == (trained.state.extension is not None)
    if trained.state.extension is None:
        # Pure trunk (including widen): official prediction equals ours.
        val = rows(package, "validation", limit=200, seed=3)
        np.testing.assert_allclose(official.predict(val.x), Predictor(out).predict_x(val.x), rtol=1e-12, atol=1e-12)


def test_all_variants_trained(trained_variants):
    assert set(CASES) <= set(trained_variants)
