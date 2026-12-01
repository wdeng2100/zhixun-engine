"""Second hardening round (rsi-11): a single failure stays inside
its round with its first cause, and the normal path is unchanged."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from core_helpers import parent as official_parent, rows  # noqa: E402
from rsi.core.types import TaskInfo  # noqa: E402
from rsi.harness import submission  # noqa: E402
from rsi.strategy import backend as B  # noqa: E402
from rsi.strategy.llm import validate_plan  # noqa: E402
from rsi.strategy.race import history_entry  # noqa: E402

TASK = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True, classes=[], paths=[])


class SdkError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------- 1. history candidates

class _Model:
    """A history model as the harness restores it (Predictor-like: predict_x)."""

    def __init__(self, state, poison=0):
        from rsi.core import forward
        self._forward, self.state, self.poison = forward, state, poison
        self.meta = state.meta

    def predict_x(self, x):
        out = np.array(self._forward.predict(self.state, x), copy=True)
        if self.poison:
            out[:self.poison] = np.nan
        return out


def test_history_entry_follows_the_candidate_rule():
    state = official_parent("A")
    va = rows("A", "validation", limit=200)
    clean = history_entry("history:a", "a", _Model(state), va, TASK)
    assert clean["qualified"] is True and clean["checks"] == [] and "nonfinite_rows" not in clean
    bad = history_entry("history:b", "b", _Model(state, poison=1), va, TASK)
    assert bad["nonfinite_rows"] == 1 and bad["qualified"] is False
    assert bad["checks"] == ["non-finite outputs on 1 validation rows"]
    # The clean entry is what the old rule gave: qualified exactly when the loss is finite, no other change.
    assert clean["qualified"] == B.finite(clean["loss"]["all"])


# ---------------------------------------------------------------- 5, 6. the plan reply

TOOLS = {"plain": object(), "new_weight": object(), "class_balance": object()}


def test_validate_plan_keeps_usable_experiments_when_a_field_has_the_wrong_type():
    good = {"hypothesis": "h", "experiments": [{"tool": "new_weight", "params": {"new_weight": 4}}], "expected": "e",
            "widen": False, "new_tool": True}
    plan, problems = validate_plan(good, TOOLS, None)
    assert problems == [] and plan == {"hypothesis": "h", "experiments": [{"tool": "new_weight", "params": {"new_weight": 4}}],
                                       "expected": "e", "widen": False, "new_tool": True, "notes": []}
    assert validate_plan({"experiments": 3, "hypothesis": "h"}, TOOLS, None) == (
        None, ["experiments is not a list", "no usable experiment"])
    plan, problems = validate_plan(dict(good, hypothesis=7, expected=["x"]), TOOLS, None)
    assert plan["experiments"] == good["experiments"] and plan["hypothesis"] == "Model gave no hypothesis."
    assert plan["expected"] == "" and {"hypothesis is not text", "missing hypothesis", "expected is not text"} <= set(problems)
    assert validate_plan("text", TOOLS, None) == (None, ["reply is not a JSON object"])


@pytest.mark.parametrize("value,want,noted", [
    (True, True, False), (False, False, False), (None, False, False), ("true", True, False), ("YES", True, False),
    ("1", True, False), ("false", False, False), ("No", False, False), ("0", False, False), ("", False, False),
    ("maybe", False, True), (1, False, True), ([], False, True)])
def test_widen_and_new_tool_are_read_strictly(value, want, noted):
    reply = {"hypothesis": "h", "experiments": [{"tool": "class_balance"}], "widen": value, "new_tool": value}
    plan, problems = validate_plan(reply, TOOLS, None)
    assert plan["widen"] is want and plan["new_tool"] is want
    assert ("widen is not a yes/no value" in problems) is noted and ("new_tool is not a yes/no value" in problems) is noted


# ---------------------------------------------------------------- 4. round budget and host limit

def _run(wall=None, elapsed=0.0, th=None):
    th = dict({"round_budget_s": 420, "reserve_s": 45, "new_tool_timeout_s": 90}, **(th or {}))
    run = SimpleNamespace(th=th, rnd=SimpleNamespace(wall_seconds=wall), t0=time.perf_counter() - elapsed,
                          time_skips=[], anomalies=[])
    for name in ("elapsed", "round_budget", "time_left", "time_allows", "trace", "host", "model_call"):
        setattr(run, name, getattr(submission.RoundRun, name).__get__(run))
    return run


def test_round_budget_follows_the_host_limit():
    assert _run().round_budget() == 420                         # no host limit: as before
    assert _run(wall=1800).round_budget() == 420                # the simulator's 1,800 s: as before
    assert _run(wall=300).round_budget() == 255                 # 300 - reserve 45
    assert _run(wall=0).round_budget() == 420 and _run(wall="x").round_budget() == 420
    plenty = _run(wall=1800, elapsed=10)
    assert plenty.time_allows("new tool") and plenty.time_skips == [] and plenty.anomalies == []
    short = _run(wall=300, elapsed=150)                          # 255 - 150 - 45 = 60 s < 90 s
    assert not short.time_allows("new tool")
    assert short.time_skips[0]["step"] == "new tool" and short.time_skips[0]["needed"] == 90
    assert "new tool skipped" in short.anomalies[0]


# ---------------------------------------------------------------- 3. inner catches keep the first cause

def test_lost_host_inside_save_restore_and_repair_raises_that_error(monkeypatch, tmp_path):
    def lost(*a, **k):
        raise SdkError("HOST_STREAM_CLOSED")

    def ordinary(*a, **k):
        raise ValueError("disk full")
    rnd = SimpleNamespace(round_index=3, artifacts=[{"artifact_id": "old"}], parent=SimpleNamespace(artifact_id="p"),
                          model=None, max_output_tokens=256, wall_seconds=None)
    run = SimpleNamespace(rnd=rnd, work=tmp_path, arrivals={}, notebook=None, rounds=[{"stage": 0, "artifact_id": "old"}],
                          anomalies=[], val=None, task=TASK, report={}, calls=[], toolbook=None, time_skips=[],
                          th={"round_budget_s": 420, "reserve_s": 45, "new_tool_timeout_s": 90, "new_tool_max_chars": 4000},
                          t0=time.perf_counter())
    for name in ("elapsed", "round_budget", "time_left", "time_allows", "trace", "host", "model_call"):
        setattr(run, name, getattr(submission.RoundRun, name).__get__(run))
    # state save
    monkeypatch.setattr(submission, "save_state", lost)
    with pytest.raises(SdkError) as info:
        submission.RoundRun.save_state_safely(run)
    assert info.value.code == "HOST_STREAM_CLOSED"
    monkeypatch.setattr(submission, "save_state", ordinary)
    assert submission.RoundRun.save_state_safely(run) is None and "state save: ValueError" in run.anomalies[-1]
    # restoring an earlier stage's artifact
    monkeypatch.setattr(submission, "restore", lost)
    with pytest.raises(SdkError) as info:
        submission.RoundRun.history_candidates(run)
    assert info.value.code == "HOST_STREAM_CLOSED"
    monkeypatch.setattr(submission, "restore", ordinary)
    assert submission.RoundRun.history_candidates(run) == [] and "restore old: ValueError" in run.anomalies[-1]
    # the repair call of a model-written tool that failed its run
    import rsi.strategy.llm as llm
    run.isolated = [("t", "code", "new", {"name": "t"})]
    run.safe_isolated = lambda name, code, source: {"name": "new_t", "ok": False, "isolation": {"stage": "run"},
                                                    "error_text": "boom"}
    monkeypatch.setattr(llm, "repair_tool", lost)
    with pytest.raises(SdkError) as info:
        submission.RoundRun.run_isolated(run, None)
    assert info.value.code == "HOST_STREAM_CLOSED"
    monkeypatch.setattr(llm, "repair_tool", ordinary)
    run.tick = lambda name: None
    out = submission.RoundRun.run_isolated(run, None)
    assert out[0]["name"] == "new_t" and run.isolated[0][3]["repair"]["problems"] == ["repair call failed: ValueError"]
    # a round's own flag that a request went out without its reply counts as a lost host as well
    rnd._outcome_unknown = True
    monkeypatch.setattr(submission, "save_state", ordinary)
    with pytest.raises(ValueError):
        submission.RoundRun.save_state_safely(run)
