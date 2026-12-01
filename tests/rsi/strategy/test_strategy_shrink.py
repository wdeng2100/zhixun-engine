"""Weak-evidence shrinkage, the mild-tier trade-off rule and the threshold override file."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from rsi.strategy import backend as B
from rsi.strategy.decide import decide
from rsi.strategy.shrink import interpolated, shrink_candidate, zero_anchor
from strategy_fakes import REG, entry

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "data" / "raw" / "official_1_0_4" / "B"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from rsi.core import load_model, load_rows, task_info
    folder = tmp_path_factory.mktemp("parent")
    shutil.copyfile(PACK / "checkpoint.npz", folder / "checkpoint.npz")
    parent = load_model(folder)
    task = task_info({"task": "regression", "metric": "rmse"}, parent.meta)
    train = load_rows(PACK / "public" / "train.jsonl", task, "train")
    val = load_rows(PACK / "public" / "validation.jsonl", task, "validation")
    keep = np.zeros(len(train.y), bool)
    keep[::25] = True
    train = B.subset(train, keep)
    train.new[-40:] = True
    vkeep = np.zeros(len(val.y), bool)
    vkeep[::20] = True
    val = B.subset(val, vkeep)
    val.new[-6:] = True
    return parent, task, train, val


def trained(parent, train, **plan):
    from rsi.core import train as core_train
    from rsi.core.types import TrainPlan
    return core_train(parent, train, TrainPlan(tool="t", params={}, epochs=3, **plan))


@pytest.mark.parametrize("structure", ["branch", "widen", "plain"])
def test_interpolate_with_zero_start_parts(setup, structure):
    from rsi.core.types import BranchSpec
    parent, task, train, val = setup
    plan = {"branch": BranchSpec(hidden=4)} if structure == "branch" else ({"widen": 3} if structure == "widen" else {})
    cand = trained(parent, train, **plan).state
    if structure == "branch":
        assert parent.extension is None and cand.extension["spec"]["branch"]
    x = val.x
    p, c = B.predict(parent, x), B.predict(cand, x)
    anchor = zero_anchor(parent, cand)
    assert np.allclose(B.predict(anchor, x), p, atol=1e-9)           # anchor = parent output
    assert np.allclose(B.predict(interpolated(parent, cand, 1.0), x), c, atol=1e-9)
    assert np.allclose(B.predict(interpolated(parent, cand, 0.0), x), p, atol=1e-9)
    half = interpolated(parent, cand, 0.5)
    if structure == "branch":
        e = half.extension["params"]
        assert np.allclose(e["branch_w2"], 0.5 * cand.extension["params"]["branch_w2"])   # zero start
        assert np.allclose(e["branch_w1"], cand.extension["params"]["branch_w1"])
    if structure == "widen":
        h = parent.meta["hidden"]
        assert np.allclose(half.trunk["w2"][h:], 0.5 * cand.trunk["w2"][h:])
    assert half.meta["steps"] == cand.meta["steps"] and np.array_equal(half.mean, parent.mean)


def test_shrink_picks_ratio_on_holdout(setup):
    from rsi.strategy.race import race
    parent, task, train, val = setup
    from rsi.core.types import TrainPlan
    results = race(parent, train, val, task, [TrainPlan(tool="new_weight", params={}, epochs=8,
                                                          sample_weight=np.where(train.new, 5.0, 1.0))], 300,
                   holdout=True)
    pe, cand = results[0], results[2]
    info = shrink_candidate(cand, pe, parent, val, task, B.thresholds())
    assert info["ok"] and info["holdout_rows"] == 10 and info["new_validation_rows"] == 6
    assert set(info["alphas"]) == {"0.25", "0.5", "0.75", "1"}
    best = min(info["alphas"].values())
    assert info["alpha"] == min(float(a) for a, e in info["alphas"].items() if e <= best + 1e-12)
    assert info["holdout_error"] == best and info["new_error"] is not None


def test_shrink_ties_take_the_smaller_ratio(setup, monkeypatch):
    from rsi.strategy.race import race
    from rsi.core.types import TrainPlan
    parent, task, train, val = setup
    results = race(parent, train, val, task, [TrainPlan(tool="new_weight", params={}, epochs=2)], 300, holdout=True)
    real = B.evaluate

    def flat(model, data, task_, mask=None):
        res = real(model, data, task_, mask)
        if res and len(data.ids) == 10:  # holdout rows: every ratio ties
            res = dict(res, rmse=1.0)
        return res
    monkeypatch.setattr(B, "evaluate", flat)
    info = shrink_candidate(results[2], results[0], parent, val, task, B.thresholds())
    assert info["alpha"] == 0.25


def test_shrink_without_holdout_keeps_candidate():
    info = shrink_candidate({"trained": object()}, {"hold_data": None}, None,
                            type("V", (), {"new": np.zeros(3, bool)})(), REG, B.thresholds())
    assert not info["ok"] and info["alpha"] == 1.0 and "holdout" in info["why"]


def test_mild_tradeoff_rule():
    parent = entry("parent", "parent", new=100, old=10, all_=20)
    cand = entry("tool", new=80, old=10.5, all_=19)  # new -20 %, old +5 %
    rep = {"tier": "mild", "evidence": "strong", "flags": [], "drift_ratio": 1.0, "rows": {"new_validation": 40}}
    th = dict(B.thresholds(), mild_old_tolerance=0.02, mild_old_rule="cap")
    assert "tool" in decide([parent, cand], rep, REG, th)["blocked"]                      # cap
    th.update(mild_old_rule="tradeoff", mild_tradeoff_k=1.0)
    d = decide([parent, cand], rep, REG, th)
    assert d["top"] == "tool" and d["table"][0]["old_allowed"] == pytest.approx(0.2)
    th["mild_tradeoff_k"] = 0.2                                                           # allows 4 % only
    assert "tool" in decide([parent, cand], rep, REG, th)["blocked"]


def test_threshold_override_file(tmp_path, monkeypatch):
    base = B.thresholds()
    assert "_override" not in base and base["mild_old_rule"] == "cap"
    path = tmp_path / "calib.json"
    path.write_text(json.dumps({"mild_old_tolerance": 0.05, "mild_old_rule": "tradeoff"}), encoding="utf-8")
    monkeypatch.setenv("RSI_THRESHOLDS", str(path))
    th = B.thresholds()
    assert th["mild_old_tolerance"] == 0.05 and th["mild_old_rule"] == "tradeoff"
    assert th["drift_ratio"] == base["drift_ratio"]                                        # untouched keys stay
    assert th["_override"]["path"] == str(path) and th["_override"]["keys"] == ["mild_old_rule", "mild_old_tolerance"]
    assert th["_override"]["sha256"].startswith("sha256:")
    from rsi.harness.submission import RoundRun
    run = RoundRun(type("R", (), {})())
    record = run.effective_thresholds()
    assert record["values"]["mild_old_tolerance"] == 0.05 and record["override"]["path"] == str(path)
