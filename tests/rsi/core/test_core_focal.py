"""Focal loss for classification: gamma 0 equals cross-entropy, gamma > 0 favours hard rows."""
import numpy as np
import pytest
import torch

from rsi.core import Predictor, TrainPlan, export, train
from rsi.core import forward
from rsi.core.checkpoint import PARAMETERS

from core_helpers import official_module, parent, rows, assert_states_equal, OFFICIAL


def test_gamma_zero_is_bitwise_default():
    base, data = parent("A"), rows("A")
    default = train(base, data, TrainPlan(tool="plain", params={}, epochs=3)).state
    focal = train(base, data, TrainPlan(tool="focal", params={}, epochs=3, loss={"kind": "focal", "gamma": 0})).state
    assert_states_equal(default, focal)


def test_gamma_positive_weights_hard_rows_more():
    base = parent("A")
    data = rows("A")
    probabilities = forward.predict(base, data.x)
    p_true = probabilities[np.arange(len(data.y)), data.y]
    hard, easy = int(np.argmin(p_true)), int(np.argmax(p_true))
    logits = torch.from_numpy(forward.model_output(base, data.x[[hard, easy]])).requires_grad_(True)
    target = torch.from_numpy(data.y[[hard, easy]])
    log_p = torch.log_softmax(logits, dim=1).gather(1, target[:, None])[:, 0]
    ce, focal = -log_p, (1 - torch.exp(log_p)) ** 2.0 * -log_p
    ratio = (focal / ce).detach().numpy()
    assert ratio[0] > ratio[1]
    plain = train(base, data, TrainPlan(tool="plain", params={}, epochs=2)).state
    weighted = train(base, data, TrainPlan(tool="focal", params={}, epochs=2, loss={"kind": "focal", "gamma": 2.0},
                                           class_weight=np.linspace(1, 2, len(base.meta["classes"])),
                                           sample_weight=np.linspace(0.5, 1.5, len(data.y)))).state
    assert max(float(np.max(np.abs(plain.trunk[k] - weighted.trunk[k]))) for k in PARAMETERS) > 1e-8


def test_focal_export_and_predict(tmp_path):
    base, data = parent("A"), rows("A", limit=200)
    plan = TrainPlan(tool="focal", params={"gamma": 1.5}, epochs=2, loss={"kind": "focal", "gamma": 1.5})
    trained = train(base, data, plan)
    export(trained, tmp_path / "c", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    official = official_module("A").Model.load(tmp_path / "c" / "checkpoint.npz")
    val = rows("A", "validation", limit=100)
    np.testing.assert_allclose(Predictor(tmp_path / "c").predict_x(val.x), official.predict(val.x), rtol=1e-12, atol=1e-14)
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == ["checkpoint.npz", "history.jsonl", "training.json"]


def test_focal_rejected_for_regression_and_bad_gamma():
    b, a = rows("B", limit=50), rows("A", limit=50)
    with pytest.raises(ValueError, match="allowed: default, asymmetric"):
        train(parent("B"), b, TrainPlan(tool="x", params={}, loss={"kind": "focal", "gamma": 2}))
    with pytest.raises(ValueError, match="allowed: default, focal"):
        train(parent("A"), a, TrainPlan(tool="x", params={}, loss={"kind": "asymmetric"}))
    for gamma in (-0.1, 5.5, True, "2"):
        with pytest.raises(ValueError):
            train(parent("A"), a, TrainPlan(tool="x", params={}, loss={"kind": "focal", "gamma": gamma}))
