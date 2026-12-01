"""Size limits: hidden <= 128, trunk + extension parameters < 100,000, files <= 16 MiB."""
import numpy as np
import pytest

from rsi.core import BranchSpec, TrainPlan, export, train
from rsi.core import checkpoint as ckpt
from rsi.core.weights import add_branch, widen

from core_helpers import parent, rows


def test_widen_beyond_128_raises():
    base = parent("A")
    with pytest.raises(ValueError):
        widen(base, 129 - base.meta["hidden"], seed=0)
    assert widen(base, 128 - base.meta["hidden"], seed=0).meta["hidden"] == 128
    with pytest.raises(ValueError):
        train(base, rows("A", limit=50), TrainPlan(tool="widen", params={}, epochs=1, widen=200))


def test_parameter_total_limit_raises():
    base = parent("A")
    data = rows("A", limit=100)
    width = len(base.meta["paths"])
    hidden = (ckpt.MAX_PARAMETERS - base.meta["parameter_count"]) // width + 1
    with pytest.raises(ValueError):
        add_branch(base, BranchSpec(hidden=hidden), data)
    add_branch(base, BranchSpec(hidden=8), data)


def test_file_size_limit_raises(tmp_path, monkeypatch):
    base = parent("B")
    data = rows("B", limit=100)
    plan = TrainPlan(tool="plain", params={}, epochs=1)
    trained = train(base, data, plan)
    monkeypatch.setattr(ckpt, "MAX_CHECKPOINT_BYTES", 1024)
    with pytest.raises(ValueError):
        export(trained, tmp_path / "out", parent=base, plan=plan, inputs={}, val_before={}, val_after={})


def test_invalid_plans_raise():
    base_a, base_b = parent("A"), parent("B")
    a, b = rows("A", limit=50), rows("B", limit=50)
    bad = [
        (base_a, a, TrainPlan(tool="x", params={}, calibration="monotone")),
        (base_a, a, TrainPlan(tool="x", params={}, loss={"kind": "asymmetric", "over": 2.0})),
        (base_b, b, TrainPlan(tool="x", params={}, class_weight=np.ones(3))),
        (base_b, b, TrainPlan(tool="x", params={}, sample_weight=np.ones(3))),
        (base_b, b, TrainPlan(tool="x", params={}, freeze=("w3",))),
        (base_b, b, TrainPlan(tool="x", params={}, batch_size=70000)),
        (base_b, b, TrainPlan(tool="x", params={}, early_stop={"source": "validation"})),
        (base_b, b, TrainPlan(tool="x", params={}, post=[{"op": "unknown"}])),
        (base_b, b, TrainPlan(tool="x", params={}, epochs=0)),
    ]
    for state, data, plan in bad:
        with pytest.raises(ValueError):
            train(state, data, plan)


def test_loader_rejects_extra_archive_entries(tmp_path):
    base = parent("B")
    raw = ckpt.checkpoint_bytes(base)
    import io, zipfile
    buffer = io.BytesIO(raw)
    with zipfile.ZipFile(buffer, "a") as archive:
        archive.writestr("extra.npy", b"0")
    (tmp_path / "checkpoint.npz").write_bytes(buffer.getvalue())
    with pytest.raises(ValueError):
        ckpt.load_model(tmp_path)
