"""Numeric hardening: one sample's numeric problem must not end the platform's prediction process, and a candidate
with such outputs must not qualify locally (rsi.core.addon_view, rsi.core.predictor, rsi.core.metrics)."""
from __future__ import annotations

import numpy as np
import pytest

import json

from core_helpers import OFFICIAL, parent, rows
from rsi.core import addon_view, forward
from rsi.core.checkpoint import clone_state, finalize_extension_spec, validate_state
from rsi.core.exporting import export
from rsi.core.metrics import classification_metrics
from rsi.core.predictor import Predictor
from rsi.core.types import Trained, TrainPlan
from rsi.core.weights import _empty_extension


def _inputs(package: str, count: int) -> list:
    """The protocol ``inputs`` of the first rows of a package's public validation file (same order as rows())."""
    lines = (OFFICIAL / package / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["inputs"] for line in lines[:count]]


def _exportable(state):
    """The state with one more cumulative step (export requires steps above the parent's; no training happened)."""
    out = clone_state(state)
    out.meta = dict(out.meta, steps=int(out.meta["steps"]) + 1)
    return out


@pytest.fixture(scope="module")
def masked():
    """Stage-1 heads with toluene masked (prior_classes vanished), then a full head that puts everything on
    toluene: the fused probability is one-hot on the masked class on every row, so the mask leaves 0 / 0."""
    base = parent("A")
    tr, va = rows("A", "train"), rows("A", "validation")
    state, rec = addon_view.view_heads(base, tr, None, va, {"op": "view_heads", "prior_classes": "vanished"},
                                       {"parent": base, "train": tr})
    toluene = base.meta["classes"].index("Toluene")
    assert rec["prior"]["factors"][toluene] == 0.0
    sat = clone_state(state)
    ext = sat.extension
    ext["spec"]["view"] = dict(ext["spec"]["view"], c_full=1.0, share=0.0)
    bias = np.array(ext["fixed"]["view_full_bias"], dtype=np.float64)
    bias[toluene] = 1e4
    ext["fixed"]["view_full_bias"] = bias
    finalize_extension_spec(ext)
    validate_state(sat)
    return base, state, sat, va, toluene


def test_a_row_with_all_mass_on_the_masked_class_stays_legal_on_every_path(masked, tmp_path):
    base, _, sat, va, toluene = masked
    x = va.x[:40]
    net = forward.predict(addon_view._strip(sat), x)
    batch = forward.predict(sat, x)
    single = np.concatenate([forward.predict(sat, x[i:i + 1]) for i in range(len(x))])
    assert np.all(np.isfinite(batch)) and np.all(np.isfinite(single))
    assert np.allclose(batch.sum(1), 1.0) and np.all(batch[:, toluene] == 0.0) and (batch.argmax(1) != toluene).all()
    assert np.allclose(single, batch, rtol=0, atol=1e-12) and np.array_equal(single.argmax(1), batch.argmax(1))
    # The fallback is the network's probabilities on the unmasked classes, renormalised.
    want = np.where(np.arange(net.shape[1]) == toluene, 0.0, net)
    assert np.allclose(batch, want / want.sum(1, keepdims=True), rtol=0, atol=1e-12)
    plan = TrainPlan(tool="view_heads", params={}, epochs=1)
    export(Trained(state=_exportable(sat), history=[], seconds=0.0, steps_added=0), tmp_path / "m", parent=base, plan=plan,
           inputs={}, val_before={}, val_after={})
    model = Predictor(tmp_path / "m")
    assert np.allclose(model.predict_x(x), batch, rtol=0, atol=1e-12)
    for i, inputs in enumerate(_inputs("A", 40)):
        if i % 9:
            continue
        scores = [d["score"] for d in model.predict_inputs(inputs)]
        assert np.all(np.isfinite(scores)) and int(np.argmax(scores)) != toluene and model.fallbacks == 0


def test_legal_rows_leaves_legal_rows_bit_for_bit_and_falls_back_to_uniform():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(4), size=6)
    prior = np.array([1.0, 1.0, 1.0, 0.0])
    out = addon_view._with_prior(p, prior, p)
    want = p * prior
    assert np.array_equal(out, want / want.sum(1, keepdims=True))                      # unchanged arithmetic
    dead = np.array([[0.0, 0.0, 0.0, 1.0]])
    assert np.array_equal(addon_view._with_prior(dead, prior, dead), [[1 / 3, 1 / 3, 1 / 3, 0.0]])
    nan = np.array([[np.nan, 0.2, 0.3, 0.5]])
    fixed = addon_view.fuse(nan, None, 0.0, None, None, 0.0, prior=prior)
    assert np.all(np.isfinite(fixed)) and fixed[0, 3] == 0.0 and np.isclose(fixed.sum(), 1.0)


def test_predictor_replaces_non_finite_outputs_instead_of_failing(masked, tmp_path, capsys):
    base, state, _, va, toluene = masked
    plan = TrainPlan(tool="view_heads", params={}, epochs=1)
    export(Trained(state=_exportable(state), history=[], seconds=0.0, steps_added=0), tmp_path / "c", parent=base, plan=plan,
           inputs={}, val_before={}, val_after={})
    model = Predictor(tmp_path / "c")
    model.predict_x = lambda x: np.full((len(x), len(model.meta["classes"])), np.nan)
    out = model.predict_inputs(_inputs("A", 1)[0])
    scores = np.array([d["score"] for d in out])
    assert np.all(np.isfinite(scores)) and scores[toluene] < scores.max() and model.fallbacks == 1
    assert np.isclose(scores[scores > 0].min(), 0.2, atol=1e-12)                         # uniform on five classes
    assert "prediction fallback" in capsys.readouterr().err
    with pytest.raises(ValueError):
        model.predict_inputs({"features": [1.0, 2.0]})                                   # schema mismatch still raises
    # Regression: the trunk network (extension dropped, clipped at 0), else 0.
    reg = parent("B")
    rx = rows("B", "validation").x[:1]
    with_ext = clone_state(reg)
    with_ext.extension = _empty_extension(with_ext.meta)
    finalize_extension_spec(with_ext.extension)
    export(Trained(state=_exportable(with_ext), history=[], seconds=0.0, steps_added=0), tmp_path / "r", parent=reg,
           plan=TrainPlan(tool="plain", params={}, epochs=1), inputs={}, val_before={}, val_after={})
    rmodel = Predictor(tmp_path / "r")
    trunk = float(forward.predict(reg, rx[:1])[0])
    rmodel.predict_x = lambda x: np.array([np.nan])
    value = rmodel.predict_inputs(_inputs("B", 1)[0])["value"]
    assert value == pytest.approx(max(0.0, trunk)) and rmodel.fallbacks == 1
    plain = Predictor(tmp_path / "r")
    plain.state.extension = None
    plain.predict_x = lambda x: np.array([-np.inf])
    assert plain.predict_inputs(_inputs("B", 1)[0]) == {"value": 0.0}


def test_classification_metrics_count_non_finite_rows_as_errors():
    p = np.array([[0.7, 0.3], [np.nan, np.nan], [0.2, 0.8]])
    y = np.array([0, 0, 1])
    m = classification_metrics(p, y)
    assert m["nonfinite_rows"] == 1 and m["accuracy"] == pytest.approx(2 / 3) and m["per_row_error"][1] == 1.0
    assert "nonfinite_rows" not in classification_metrics(p[[0, 2]], y[[0, 2]])         # clean rows: as before


def test_export_writes_a_history_whose_loss_went_non_finite_mid_training(tmp_path):
    base = parent("A")
    state = _exportable(base)
    history = [{"epoch": 1, "step": 5, "loss": float("inf")}, {"epoch": 2, "step": 10, "loss": np.float64("nan")},
               {"epoch": 3, "step": 15, "loss": 0.25}]
    export(Trained(state=state, history=history, seconds=0.0, steps_added=1), tmp_path / "h", parent=base,
           plan=TrainPlan(tool="plain", params={}, epochs=3), inputs={}, val_before={}, val_after={})
    lines = [json.loads(l) for l in (tmp_path / "h" / "history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [l["loss"] for l in lines] == [None, None, 0.25]
