"""Decision table and final choice on the real numbers of official A rounds 6-10 (live 27B run, K1 thresholds)."""
import json
from pathlib import Path

import numpy as np

from rsi.strategy import Notebook, backend as B
from rsi.strategy.decide import choose, decide
from rsi.strategy.llm import MockModel
from rsi.core.types import TaskInfo

FIX = json.loads((Path(__file__).parent / "fixtures" / "live_a_rounds_6_10.json").read_text(encoding="utf-8"))
TASK = TaskInfo(kind="classification", metric="macro_f1", higher_is_better=True, classes=[], paths=[])
TH = dict(B.thresholds(), mild_old_tolerance=0.05, weak_shrink=False, mild_rank="all")


def entries(round_):
    out = []
    for r in FIX["rounds"][round_]["results"]:
        m = {k: (v or None) for k, v in (r["metrics"] or {}).items()}
        loss = {k: (None if not m.get(k) else -m[k]["metric"]) for k in ("all", "new", "old")}
        out.append(dict(r, metrics=m, loss=loss, checks=[], per_row_new=None))
    return out


def run(round_):
    worse = any("previous stage" in r for r in FIX["rounds"][round_]["recorded"]["tier_reasons"])
    rep = dict(FIX["rounds"][round_]["report"], stage_worse=worse)
    return decide(entries(round_), rep, TASK, TH)


def test_weak_evidence_without_trade_is_not_gated():
    # Rounds 6 and 10: jump tier, 7 new validation rows; candidates better on new, old and all rows.
    for round_ in ("6", "10"):
        d = run(round_)
        assert d["tier"] == "jump" and d["evidence"] == "weak"
        assert d["eligible"], round_
        assert all(not req for req in d["weak_support_required"].values())
        assert not any("5.3" in v for v in d["gated"].values())
    # Jump tier ranks on new rows; all three reach 1.0 there, so plain leads the tie (all rows 0.763 -> 0.955).
    assert run("10")["top"] == "plain" and set(run("10")["eligible"]) == {"plain", "class_balance", "confusion_pair"}
    assert run("6")["top"] == "confusion_pair"


def test_weak_support_still_required_on_a_trade():
    # Round 7 numbers with confusion_pair's old rows made 3 % worse (inside the 5 % cap): the trade needs 5.3.
    res = entries("7")
    cp = next(r for r in res if r["name"] == "confusion_pair")
    parent = next(r for r in res if r["kind"] == "parent")
    cp["error"] = dict(cp["error"], old=parent["error"]["old"] * 1.03)
    d = decide(res, dict(FIX["rounds"]["7"]["report"]), TASK, TH)
    assert d["weak_support_required"]["confusion_pair"] and "5.3" in d["gated"]["confusion_pair"]


def platform(d):
    # Platform and local values agree (rsi-4: a missing value is an anomaly, no longer "consistent").
    return {"parent_artifact_id": "parent-art", "metric": "macro_f1", "local": {n: 0.9 for n in d["submit"]},
            "history": {}, "options": {},
            "submitted": {n: {"artifact_id": "art-" + n, "summary": {"metrics": {"macro_f1": 0.9}}} for n in d["submit"]}}


def test_final_choice_stays_inside_the_eligible_set():
    for round_ in ("7", "8", "9"):
        d = run(round_)
        assert d["eligible"] and not any(n.startswith("history:") for n in d["eligible"])
        reply = FIX["rounds"][round_]["choose_reply"]          # the real reply chose "parent"
        model = MockModel(replies=[reply])
        out = choose(model, d, platform(d), notebook=Notebook(), calls=[])
        assert "parent" not in out["options"] and out["selected"] == d["submit"][0]
        assert out["override"]["wanted"] == "parent"
        prompt = json.loads(model.requests[0]["messages"][1]["content"])
        assert [o["name"] for o in prompt["options"]] == d["submit"]
        assert all({"name", "rank"} <= set(o) for o in prompt["options"])
        assert "not selectable" in prompt["unavailable"] and "parent" in prompt["unavailable"]
        assert "history:sim-A-r03-c1" in prompt["unavailable"]


def test_empty_eligible_set_keeps_parent():
    d = {"eligible": [], "submit": [], "tier": "mild", "evidence": "weak", "metric": "macro_f1", "blocked": {"x": "old"},
         "gated": {}}
    out = choose(MockModel(), d, platform(d), notebook=Notebook(), calls=[{"call_id": "earlier"}])
    assert out["selected"] == "parent" and out["call"] is None
