"""Exercise opt-in support backoff from the strategy race through exported single-row inference."""
from dataclasses import replace

import numpy as np

from core_helpers import parent, task
from rsi.core import Dataset, TrainPlan, export, forward, train
from rsi.core.predictor import Predictor
from rsi.strategy.race import race, summary


def test_guarded_candidate_round_trip_and_extension(tmp_path):
    p = parent("C")
    rng = np.random.default_rng(73)
    z = rng.normal(size=(320, len(p.mean)))
    x = p.mean + z * p.scale
    fit = Dataset(x, 40 + 10 * np.tanh(z[:, 0]), [str(i) for i in range(len(x))],
                  np.zeros(len(x), bool), np.zeros(len(x), int), "train")
    raw = np.vstack((x[:4], p.mean + 1000 * p.scale, p.mean - 1000 * p.scale))
    val = Dataset(raw, np.full(len(raw), 40.), [f"v{i}" for i in range(len(raw))],
                  np.arange(len(raw)) >= len(raw) - 2, np.zeros(len(raw), int), "validation")
    op = {"op": "tree_residual", "rounds": 5, "min_child_weight": 2, "up": None}
    plan = TrainPlan(tool="boost_residual", params={}, epochs=1, seed=0, post=[op])
    candidates = race(p, fit, val, task("C"), [plan], 60, holdout=False, thresholds={"tree_support_guard": True})
    entry = next(c for c in candidates if c["tool"] == plan.tool)
    assert entry["qualified"], entry["error_text"] or entry["checks"]
    assert summary(entry)["new_row_support"] == {"rows": 2, "affected": 2, "mean_anchor_weight": 1.0}
    trained = entry["trained"]
    ext = trained.state.extension
    spec = ext["spec"]["tree"]
    assert spec["support_limit"] > 0 and "support_guard" not in op
    export(trained, tmp_path / "candidate", parent=p, plan=entry["plan"], inputs={}, val_before={}, val_after={})
    loaded = Predictor(tmp_path / "candidate")
    batch = loaded.predict_x(raw)
    row_predictions = [loaded.predict_inputs({"sensors": r[:-3].tolist(), "settings": r[-3:].tolist()})["value"]
                       for r in raw]
    np.testing.assert_allclose(row_predictions, batch, atol=1e-9, rtol=0)
    unguarded = train(p, fit, plan).state
    assert "support_limit" not in unguarded.extension["spec"]["tree"]
    np.testing.assert_array_equal(unguarded.extension["fixed"]["tree_leaf"], ext["fixed"]["tree_leaf"])
    np.testing.assert_allclose(batch[:4], forward.predict(unguarded, raw[:4]), atol=1e-9, rtol=0)
    # An extreme row reaches the original anchor, subject to the training-label cap.
    from rsi.core.addon_tree import _regime
    caps = ext["fixed"]["tree_cap"][_regime(ext["fixed"], spec, raw[-2:])]
    max_target = caps * p.meta["target_scale"] + p.meta["target_mean"]
    np.testing.assert_allclose(batch[-2:], np.minimum(forward.predict(p, raw[-2:]), max_target), atol=1e-9)
    second = train(loaded.state, fit, replace(plan, post=[dict(op, mode="extend")])).state
    assert second.extension["spec"]["tree"]["support_limit"] == spec["support_limit"]
    np.testing.assert_allclose(forward.predict(second, raw[-2:]), batch[-2:], atol=1e-9)
