"""Threshold refresh_heads (rsi.strategy.race.refresh_plan): every classification candidate without view_heads of
its own refits the parent's view heads on its training rows; off, the parent's arrays pass through unchanged."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from core_helpers import parent as official_parent, rows, take  # noqa: E402
from rsi.core import train  # noqa: E402
from rsi.core.types import TaskInfo, TrainPlan  # noqa: E402
from rsi.strategy import backend as B  # noqa: E402
from rsi.strategy.race import race, refresh_plan, summary  # noqa: E402
from rsi.strategy.shrink import anchor_matches  # noqa: E402

TASK = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True, classes=[], paths=[])
KEEP = {"op": "view_heads", "keep": True}


@pytest.fixture(scope="module")
def arrival():
    """Parent with heads chosen on batch 1; training rows extended by part of batch 2 (stage 1)."""
    base = official_parent("A")
    tr, va = rows("A", "train"), rows("A", "validation")
    heads = train(base, tr, TrainPlan(tool="view_heads", params={}, epochs=3, post=[{"op": "view_heads"}]), val=va).state
    order = np.random.default_rng(7).permutation(len(va.y))
    to_train, rest = np.sort(order[:300]), np.sort(order[300:])
    part = take(va, to_train)
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, part.x]), np.concatenate([tr.y, part.y])
    cum.ids = tr.ids + part.ids
    cum.new = np.concatenate([np.zeros(len(tr.y), bool), np.ones(len(part.y), bool)])
    cum.group = cum.new.astype(np.int64)
    val = take(va, rest)
    val.new = np.ones(len(rest), bool)
    val.group = np.ones(len(rest), np.int64)
    return base, heads, cum, val


def test_refresh_plan_conditions(arrival):
    base, heads, _, _ = arrival
    plan = TrainPlan(tool="plain", params={}, post=[{"op": "interpolate", "alphas": [0.5, 1.0]}])
    on = {"refresh_heads": True}
    out = refresh_plan(plan, heads, TASK, on)
    assert out is not plan and out.post == plan.post + [KEEP] and len(plan.post) == 1     # appended last, copy
    assert refresh_plan(plan, heads, TASK, {}) is plan                                     # off by default
    assert refresh_plan(plan, base, TASK, on) is plan                                      # parent without heads
    assert refresh_plan(plan, heads, replace(TASK, kind="regression"), on) is plan
    own = TrainPlan(tool="view_heads", params={}, post=[{"op": "view_heads"}])
    assert refresh_plan(own, heads, TASK, on) is own                                       # the tool's own choice
    extra = refresh_plan(own, heads, TASK, dict(on, view_heads_op={"forward": "unseen"}))
    assert extra.post == [{"op": "view_heads", "forward": "unseen"}] and own.post == [{"op": "view_heads"}]
    assert refresh_plan(plan, heads, TASK, {"view_heads_op": {"forward": "unseen"}}) is plan


def test_race_refreshes_the_heads_of_plain_only_when_on(arrival):
    _, heads, cum, val = arrival
    th = dict(B.thresholds(), evidence_strong=1)              # no training holdout: one training per plan
    plans = [TrainPlan(tool="plain", params={}, epochs=2, seed=0)]
    off = race(heads, cum, val, TASK, plans, 600.0, thresholds=th)[1]
    on = race(heads, cum, val, TASK, plans, 600.0, thresholds=dict(th, refresh_heads=True))[1]
    parent_ext, off_ext, on_ext = heads.extension, off["trained"].state.extension, on["trained"].state.extension
    assert "heads_refresh" not in off and on["heads_refresh"] and summary(on)["heads_refresh"]
    assert all(np.array_equal(off_ext["fixed"][k], parent_ext["fixed"][k]) for k in parent_ext["fixed"])
    assert off_ext["spec"]["view"] == parent_ext["spec"]["view"]
    assert set(on_ext["fixed"]) == set(parent_ext["fixed"])
    assert not np.array_equal(on_ext["fixed"]["view_full_mu"], parent_ext["fixed"]["view_full_mu"])
    names = ("pair", "pair_views", "full_view", "shrink", "pair_shrink", "c_full", "share", "stage")
    assert {k: on_ext["spec"]["view"][k] for k in names} == {k: parent_ext["spec"]["view"][k] for k in names}
    assert on["plan"].post[-1] == KEEP and plans[0].post == []
    # The network is the same training either way; only the heads differ.
    assert all(np.array_equal(on["trained"].state.trunk[k], off["trained"].state.trunk[k]) for k in on["trained"].state.trunk)
    record = [h for h in on["trained"].history if h.get("post") == "view_heads"][-1]
    assert record["selected_by"] == "parent's setting (keep)"


def test_shrink_anchor_compares_networks_when_heads_were_refitted(arrival):
    _, heads, cum, val = arrival
    refit = train(heads, cum, TrainPlan(tool="plain", params={}, epochs=1, post=[KEEP]), val=val).state
    assert not anchor_matches(heads, refit, val.x)              # the anchor carries the refitted heads
    assert anchor_matches(heads, refit, val.x, heads=False)     # its network is the parent's


def test_view_heads_op_reaches_the_appended_refit(arrival):
    _, heads, _, _ = arrival
    plan = TrainPlan(tool="plain", params={}, post=[])
    th = {"refresh_heads": True, "view_heads_op": {"prior_power": 1.0, "absent_shift": 1.0, "keep": False}}
    out = refresh_plan(plan, heads, TASK, th)
    assert out.post == [{"op": "view_heads", "keep": True, "prior_power": 1.0, "absent_shift": 1.0}]   # keep stays
    assert refresh_plan(plan, heads, TASK, {"refresh_heads": True}).post == [KEEP]                     # as before


def _child_dir(heads, cum, val, tmp_path):
    """A model-written tool's output: the parent's network trained one more epoch, the parent's arrays carried."""
    from rsi.core.exporting import export
    plan = TrainPlan(tool="plain", params={}, epochs=1, seed=0)
    trained = train(heads, cum, plan, val=val)
    export(trained, tmp_path / "child", parent=heads, plan=plan, inputs={}, val_before={}, val_after={})
    return tmp_path / "child"


def test_isolated_tool_refits_the_heads_only_when_on(arrival, tmp_path, monkeypatch):
    from rsi.strategy import newtool, toolbook
    _, heads, cum, val = arrival
    child = _child_dir(heads, cum, val, tmp_path)
    monkeypatch.setattr(newtool, "run_tool", lambda *a, **k: newtool.ToolOutcome(ok=True, stage="done", out_dir=str(child)))
    th = dict(B.thresholds())
    off = toolbook.isolated_entry("t", "code", "new", heads, tmp_path, cum, val, TASK, tmp_path, dict(th, refresh_heads=False))
    on = toolbook.isolated_entry("t", "code", "new", heads, tmp_path, cum, val, TASK, tmp_path, dict(th, refresh_heads=True))
    parent_ext, off_ext, on_ext = heads.extension, off["trained"].state.extension, on["trained"].state.extension
    assert "heads_refresh" not in off and on["heads_refresh"] and off["trained"].history == []
    assert all(np.array_equal(off_ext["fixed"][k], parent_ext["fixed"][k]) for k in parent_ext["fixed"])
    assert not np.array_equal(on_ext["fixed"]["view_full_mu"], parent_ext["fixed"]["view_full_mu"])
    record = on["trained"].history[-1]
    assert record["post"] == "view_heads" and record["selected_by"] == "parent's setting (keep)"
    assert all(np.array_equal(on["trained"].state.trunk[k], off["trained"].state.trunk[k]) for k in on["trained"].state.trunk)
    assert on["qualified"] and on["metrics"]["all"] != off["metrics"]["all"]
    prior = toolbook.isolated_entry("t", "code", "new", heads, tmp_path, cum, val, TASK, tmp_path,
                                    dict(th, refresh_heads=True, view_heads_op={"prior_power": 1.0}))
    assert "prior" in prior["trained"].history[-1]


def test_refresh_weight_reaches_every_view_heads_operation(arrival):
    _, heads, _, _ = arrival
    plan = TrainPlan(tool="plain", params={}, post=[])
    th = {"refresh_heads": True, "refresh_weight": 10, "view_heads_op": {"prior_classes": "vanished"}}
    assert refresh_plan(plan, heads, TASK, th).post == [{"op": "view_heads", "keep": True, "prior_classes": "vanished",
                                                         "head_new_weight": 10.0}]
    own = TrainPlan(tool="view_heads", params={}, post=[{"op": "view_heads"}])
    assert refresh_plan(own, heads, TASK, th).post == [{"op": "view_heads", "prior_classes": "vanished", "head_new_weight": 10.0}]
    assert refresh_plan(plan, heads, TASK, {"refresh_heads": True, "refresh_weight": 0}).post == [KEEP]


def test_race_flags_the_refresh_when_view_heads_op_adds_keys(arrival):
    from rsi.strategy.race import _refreshed
    _, heads, cum, val = arrival
    plan = TrainPlan(tool="plain", params={}, post=[])
    th_op = {"refresh_heads": True, "view_heads_op": {"prior_classes": "vanished", "prior_expect": 20}}
    assert _refreshed(plan, refresh_plan(plan, heads, TASK, th_op))                         # keys merged: still a refresh
    own = TrainPlan(tool="view_heads", params={}, post=[{"op": "view_heads"}])
    assert not _refreshed(own, refresh_plan(own, heads, TASK, th_op))                       # its own op, nothing appended
    assert not _refreshed(plan, refresh_plan(plan, heads, TASK, {}))                        # off
    th = dict(B.thresholds(), evidence_strong=1, refresh_heads=True, view_heads_op={"prior_classes": "vanished"})
    entry = race(heads, cum, val, TASK, [TrainPlan(tool="plain", params={}, epochs=1, seed=0)], 600.0, thresholds=th)[1]
    assert entry["heads_refresh"] and summary(entry)["heads_refresh"]


def test_a_candidate_with_non_finite_outputs_does_not_qualify(arrival, monkeypatch):
    from rsi.core import forward
    from rsi.strategy.race import output_checks
    _, heads, cum, val = arrival
    th = dict(B.thresholds(), evidence_strong=1)
    plans = [TrainPlan(tool="plain", params={}, epochs=1, seed=0)]
    clean = race(heads, cum, val, TASK, plans, 600.0, thresholds=th)
    assert clean[1]["qualified"] and "nonfinite_rows" not in clean[1]
    real = forward.predict

    def poisoned(state, x):                              # the candidate (not the parent) gives NaN on two rows
        out = real(state, x)
        if state is not heads and len(x) == len(val.y):
            out = np.array(out, copy=True)
            out[:2] = np.nan
        return out
    monkeypatch.setattr(forward, "predict", poisoned)
    entries = race(heads, cum, val, TASK, plans, 600.0, thresholds=th)
    parent, cand = entries[0], entries[1]
    assert cand["nonfinite_rows"] == 2 and not cand["qualified"]
    assert "non-finite outputs on 2 validation rows" in cand["checks"]
    assert parent.get("qualified", True) and "nonfinite_rows" not in parent
    assert output_checks({}) == []
