"""Ranking sign under blended evidence and the primary-metric gain gate, on real K1 calibration numbers
(official A drift stages 2-4, twin gas stage 3)."""
import json
from pathlib import Path

import pytest

from rsi.core.types import TaskInfo
from rsi.strategy import backend as B
from rsi.strategy.decide import decide, primary_gain
from strategy_fakes import REG, entry

CASES = json.loads((Path(__file__).parent / "fixtures" / "calibration_k1_cases.json").read_text(encoding="utf-8"))["cases"]
CLS = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True, classes=[], paths=[])
TH = dict(B.thresholds(), mild_old_tolerance=0.05, weak_shrink=False, mild_rank="all")


def entries(case):
    out = []
    for r in CASES[case]["results"]:
        m = r["metrics"] or {}
        loss = {k: (None if not m.get(k) else -m[k]["metric"]) for k in ("all", "new", "old")}
        out.append(dict(r, loss=loss, checks=[], per_row_new=None))
    return out


def run(case):
    return decide(entries(case), dict(CASES[case]["report"]), CLS, TH)


def test_a_drift_stage2_keeps_parent():
    d = run("A_drift_stage2")            # plain equals the parent on new rows and holdout
    assert d["tier"] == "jump" and d["top"] is None and d["gated"]["plain"] == "not better than the parent"


@pytest.mark.parametrize("case", ["A_drift_stage3", "A_drift_stage4", "twin_gas_stage3"])
def test_launches_after_the_fix(case):
    recorded = CASES[case]["recorded"]
    assert recorded["eligible"] == [] and recorded["gated"]["plain"] == "not better than the parent"
    d = run(case)
    assert d["tier"] == "jump" and d["evidence"] == "medium" and "holdout" in d["rank_basis"]
    assert "plain" in d["eligible"] and d["top"] is not None


def test_twin_gas_gain_on_macro_f1():
    res = {r["name"]: r for r in entries("twin_gas_stage3")}
    # Same 3 wrong rows out of 13 before and after (error rate unchanged), macro F1 0.594 -> 0.768.
    assert res["plain"]["error"]["new"] == res["parent"]["error"]["new"]
    gain = primary_gain(res["plain"], res["parent"], CLS)
    assert gain == pytest.approx((0.406061 - 0.231548) / 0.406061, rel=1e-4) and gain > TH["jump_new_gain"]
    assert run("twin_gas_stage3")["table"][0]["new_gain"] == pytest.approx(gain)


def test_holdout_term_direction_for_both_tasks():
    rep = {"tier": "jump", "evidence": "medium", "flags": [], "drift_ratio": 3.0, "rows": {"new_validation": 14}}
    # Classification: same (slightly better) new-row metric, lower holdout error must rank better. rsi-4: the
    # candidates improve new rows a little (0.70 -> 0.71) because the jump tier now requires a new-row gain > 0.
    parent = entry("parent", "parent", new=0.7, old=0.9, all_=0.9, holdout=0.2, task=CLS)
    better = entry("plain", new=0.71, old=0.9, all_=0.9, holdout=0.1, task=CLS)
    worse = entry("x", new=0.71, old=0.9, all_=0.9, holdout=0.3, task=CLS)
    th = dict(TH, jump_new_gain=-1.0)  # isolate the ranking
    d = decide([parent, better, worse], rep, CLS, th)
    assert d["ranks"]["plain"] < d["parent_rank"] and "x" in d["gated"]
    # Regression unchanged: lower error and lower holdout rank better.
    p = entry("parent", "parent", new=100.0, old=10.0, holdout=50.0)
    c = entry("plain", new=60.0, old=10.0, holdout=40.0)
    d = decide([p, c], rep, REG, TH)
    assert d["ranks"]["plain"] == pytest.approx(0.5 * 0.6 + 0.5 * 0.8) and d["parent_rank"] == pytest.approx(1.0)


def test_large_gain_tier_condition_uses_primary_metric():
    from rsi.strategy.decide import drift_tier
    rep = {"tier": "mild", "evidence": "strong", "flags": [], "drift_ratio": 1.0, "rows": {"new_validation": 40}}
    parent = entry("parent", "parent", new=0.40, old=0.9, task=CLS)
    # Error rate unchanged, macro F1 0.40 -> 0.75 (1 - F1: 0.60 -> 0.25, a 58 % drop): jump.
    cand = entry("plain", new=0.75, old=0.9, task=CLS)
    parent["error"]["new"] = cand["error"]["new"] = 0.25
    tier, reasons = drift_tier([parent, cand], rep, TH, CLS)
    assert tier == "jump" and "macro_f1 error form" in reasons[0]
    # Error rate halved but 1 - F1 only 0.60 -> 0.45 (25 %): this condition does not fire.
    cand2 = entry("plain", new=0.55, old=0.9, task=CLS)
    parent["error"]["new"], cand2["error"]["new"] = 0.4, 0.1
    assert drift_tier([parent, cand2], rep, TH, CLS)[0] == "mild"
    # Regression keeps the error metric (RMSE).
    p, c = entry("parent", "parent", new=100.0, old=50.0), entry("plain", new=40.0, old=50.0)
    assert drift_tier([p, c], rep, TH, REG)[0] == "jump"
