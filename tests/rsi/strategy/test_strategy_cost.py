"""Resource switches of rsi-10 (thresholds holdout_needs_new, race_holdout, new_tool_unrankable_skip,
isolated_forward, gain_forward_rank); every default keeps the earlier behaviour."""
import importlib

import numpy as np
import pytest

from rsi.core.types import TrainPlan, Trained
from rsi.harness import submission
from rsi.strategy import backend as B
from rsi.strategy.race import holdout_idle, race
from strategy_fakes import REG, FakeCore, dataset, state

race_mod = importlib.import_module("rsi.strategy.race")  # the module (rsi.strategy re-exports the function race)


def _data(new_validation: bool):
    new = np.r_[np.zeros(20, bool), np.ones(8, bool)]
    tr = dataset(np.zeros((28, 2)), np.r_[np.full(20, 1.0), np.full(8, 3.0)], new=new)
    va_new = [0, 0, 0, 1, 1, 1] if new_validation else [0] * 6
    va = dataset(np.zeros((6, 2)), np.r_[1.0, 1, 1, 3, 3, 3], role="validation", new=va_new)
    return tr, va


def _race(th, new_validation):
    fake = FakeCore()
    B.use(core=fake)
    try:
        tr, va = _data(new_validation)
        plans = [TrainPlan(tool="new_weight", params={"shift": 1.0}, sample_weight=np.ones(28))]
        out = race(state(bias=1.0), tr, va, REG, plans, budget_s=100, thresholds=dict(B.thresholds(), **th))
        return out, fake.trained
    finally:
        B.use()


def test_holdout_idle_condition():
    assert not holdout_idle(0, {"weak_shrink": False})                       # switch off
    assert holdout_idle(0, {"holdout_needs_new": True, "weak_shrink": False})
    assert not holdout_idle(0, {"holdout_needs_new": True})                  # weak_shrink defaults to on
    assert not holdout_idle(3, {"holdout_needs_new": True, "weak_shrink": False})


def test_holdout_needs_new_skips_the_second_training_without_new_validation_rows():
    out, trained = _race({}, new_validation=False)                          # default: holdout as before
    assert ("new_weight", 26) in trained and out[0].get("holdout") is not None
    out, trained = _race({"holdout_needs_new": True, "weak_shrink": False}, new_validation=False)
    assert ("new_weight", 26) not in trained and ("plain", 26) not in trained
    assert out[0].get("holdout") is None and out[0].get("hold_data") is None
    assert [r["error"] for r in out] == [r["error"] for r in _race({}, new_validation=False)[0]]
    # With new validation rows the holdout stays (the decision blends it in).
    out, trained = _race({"holdout_needs_new": True, "weak_shrink": False}, new_validation=True)
    assert ("new_weight", 26) in trained and out[2]["holdout"] == pytest.approx(1.0)


def test_race_holdout_false_drops_the_holdout_under_weak_evidence():
    out, trained = _race({"race_holdout": False}, new_validation=True)
    assert all(rows == 28 for _, rows in trained) and out[0].get("holdout") is None


def _run(**th):
    run = submission.RoundRun.__new__(submission.RoundRun)
    run.th, run.B = dict(th), B
    run.new_tool_skipped = None
    return run


FORWARD = {"rank_forward": True, "forward_probe": True}


def test_unrankable_new_tool():
    report = {"objects": {"unseen_validation": 4}}
    assert _run(**FORWARD).unrankable_new_tool(report) is None                         # switch off
    why = _run(new_tool_unrankable_skip=True, **FORWARD).unrankable_new_tool(report)
    assert why and "4 probe objects" in why
    assert _run(new_tool_unrankable_skip=True, **FORWARD).unrankable_new_tool({"objects": {"unseen_validation": 0}}) is None
    assert _run(new_tool_unrankable_skip=True, rank_forward=False, forward_probe=True).unrankable_new_tool(report) is None
    assert _run(new_tool_unrankable_skip=True, isolated_forward=True, **FORWARD).unrankable_new_tool(report) is None


def test_write_new_tool_is_skipped_when_unrankable(monkeypatch):
    from rsi.strategy import llm
    monkeypatch.setattr(llm, "write_tool", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no code call")))
    run = _run(new_tool_unrankable_skip=True, max_new_tools=2, **FORWARD)
    run.anomalies, run.isolated = [], []
    run.toolbook = type("Book", (), {"can_write": lambda self, limit: True})()
    out = run.write_new_tool({"new_tool_trigger": True, "objects": {"unseen_validation": 2}}, {})
    assert out is None and run.isolated == [] and "probe objects" in run.new_tool_skipped and not run.anomalies


def test_isolated_forward_measures_isolated_runs_on_the_probe(monkeypatch):
    calls = []
    monkeypatch.setattr(race_mod, "measure", lambda model, val, task, hold=None, probe=None:
                        calls.append(probe) or {"object_loss": {"o1": 1.0}})
    monkeypatch.setattr(race_mod, "add_forward", lambda entry, parent, task, probe: entry.update(forward={"ratio": 0.9}))
    trained = Trained(state=state(), history=[], seconds=0.0, steps_added=1)
    probe = {"objects": ["o1"], "status": "ok"}
    entries = [{"name": "new_x", "ok": True, "trained": trained}, {"name": "new_y", "ok": False}]
    run = _run()
    run.val, run.task = None, REG
    run.isolated_forward(entries, {"probe_info": probe})                   # switch off: unchanged
    assert not calls and "forward" not in entries[0]
    run.th["isolated_forward"] = True
    run.isolated_forward(entries, {"probe_info": probe})
    assert calls == [probe] and entries[0]["forward"] == {"ratio": 0.9} and "forward" not in entries[1]
    run.isolated_forward(entries, {})                                      # no probe objects: nothing to measure
    assert len(calls) == 1


def test_gain_forward_rank():
    parent = {"name": "parent", "loss": {"all": 2.0, "new": 2.0}}
    cand = {"name": "c", "loss": {"all": 1.9, "new": 1.8}, "forward": {"ratio": 0.95}}
    decision = {"basis": "forward", "forward": {"new_rows": True}, "ranks": {"c": 0.9671}}
    off = _run()
    assert off.forward_ranks(decision) is None
    assert off.gain(cand, parent, "forward") == pytest.approx(0.05)
    on = _run(gain_forward_rank=True)
    ranks = on.forward_ranks(decision)
    assert on.gain(cand, parent, "forward", ranks) == pytest.approx(1 - 0.9671)
    assert on.gain(parent, parent, "forward", ranks) == 0.0                 # the parent is not ranked: 0 as before
    assert on.forward_ranks(dict(decision, forward={"new_rows": False})) is None
    assert on.forward_ranks(dict(decision, basis="new")) is None
