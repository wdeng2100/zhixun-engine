"""R15: exported main + extension files restore in a new process, predict identically and keep training."""
import json
import subprocess
import sys

import numpy as np
import pytest

from rsi.core import BranchSpec, Predictor, TrainPlan, export, train

from core_helpers import PROJECT, parent, rows, with_new_rows

CHILD = r"""
import json, sys
import numpy as np
from pathlib import Path
from rsi.core import Predictor, TrainPlan, load_model, export
from rsi.core.types import Dataset
model_dir, x_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
arrays = np.load(x_path)
predictor = Predictor(model_dir)
torch_loaded_by_predictor = "torch" in sys.modules
prediction = predictor.predict_x(arrays["vx"])
state = load_model(model_dir)
from rsi.core import train
data = Dataset(x=arrays["tx"], y=arrays["ty"], ids=[str(i) for i in range(len(arrays["ty"]))],
               new=np.zeros(len(arrays["ty"]), dtype=bool), group=np.zeros(len(arrays["ty"]), dtype=np.int64), role="train")
plan = TrainPlan(tool="plain", params={}, epochs=1, batch_size=len(arrays["ty"]))
trained = train(state, data, plan)
export(trained, out_dir, parent=state, plan=plan, inputs={}, val_before={}, val_after={})
print(json.dumps({"prediction": prediction.tolist(), "steps": state.meta["steps"], "epochs": state.meta["epochs"],
                  "torch_before_train": torch_loaded_by_predictor, "new_steps": trained.state.meta["steps"],
                  "extension": state.extension is not None, "digests": state.digests}))
"""


@pytest.mark.parametrize("package,variant", [("A", "trunk"), ("A", "branch"), ("B", "trunk"), ("B", "branch")])
def test_round_trip_in_new_process(tmp_path, package, variant):
    base = parent(package)
    data = with_new_rows(rows(package, limit=400, seed=6))
    val = rows(package, "validation", limit=200, seed=7)
    plan = TrainPlan(tool=variant, params={}, epochs=2, learning_rate=0.01)
    if variant == "branch":
        plan.branch = BranchSpec(hidden=4, novelty_gate=True, derived=["arcsinh"], seed=2)
        plan.calibration = "monotone" if base.meta["task"] == "regression" else None
    trained = train(base, data, plan)
    first = tmp_path / "round1"
    result = export(trained, first, parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    assert ("extension.npz" in result["checkpoint_paths"]) == (variant == "branch")
    expected = Predictor(first).predict_x(val.x)
    np.testing.assert_allclose(expected, __import__("rsi.core.forward", fromlist=["predict"]).predict(trained.state, val.x),
                               rtol=1e-13, atol=1e-13)
    np.savez(tmp_path / "x.npz", vx=val.x, tx=data.x[:64], ty=data.y[:64])
    completed = subprocess.run([sys.executable, "-c", CHILD, str(first), str(tmp_path / "x.npz"), str(tmp_path / "round2")],
                               cwd=PROJECT, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    child = json.loads(completed.stdout.strip().splitlines()[-1])
    # BLAS thread counts may differ between processes, so allow a few ULPs.
    np.testing.assert_allclose(np.asarray(child["prediction"]), expected, rtol=1e-12, atol=1e-14)
    assert child["steps"] == trained.state.meta["steps"]
    assert child["epochs"] == trained.state.meta["epochs"]
    assert child["torch_before_train"] is False
    assert child["new_steps"] == trained.state.meta["steps"] + 1
    assert child["extension"] == (variant == "branch")
    assert child["digests"] == result["digests"]
    second = json.loads((tmp_path / "round2" / "training.json").read_text(encoding="utf-8"))
    assert second["parent_checkpoint_sha256"] == result["digests"]["checkpoint.npz"]
    assert second["initial_steps"] == trained.state.meta["steps"]
    assert second["final_steps"] == trained.state.meta["steps"] + 1


def test_missing_extension_is_an_error(tmp_path):
    base = parent("B")
    data = rows("B", limit=300)
    plan = TrainPlan(tool="branch", params={}, epochs=1, branch=BranchSpec(hidden=3))
    export(train(base, data, plan), tmp_path / "c", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    (tmp_path / "c" / "extension.npz").unlink()
    with pytest.raises(ValueError):
        Predictor(tmp_path / "c")
