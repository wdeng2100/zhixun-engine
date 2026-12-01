import json
import time

import numpy as np
import pytest

from rsi.strategy import Notebook, backend as B, mark_arrivals, write_arrivals
from rsi.strategy.arrivals import fingerprints
from rsi.strategy.diagnose import diagnose, regime_scan
from rsi.strategy.llm import MockModel, default_experiment, parse_reply, plan_experiments
from rsi.strategy.race import race
from strategy_fakes import CLS, REG, FakeCore, FakeTool, dataset, state


# ------------------------------------------------------------------ arrivals

def test_fingerprint_ignores_order_and_ids():
    a = dataset([[1, 2], [3, 4], [5, 6]], [1.0, 2.0, 3.0])
    b = dataset([[5, 6], [1, 2], [3, 4]], [3.0, 1.0, 2.0])
    b.ids = ["x", "y", "z"]
    assert sorted(fingerprints(a).tolist()) == sorted(fingerprints(b).tolist())
    c = dataset([[1, 2]], [9.0])  # same inputs, other answer
    assert fingerprints(c)[0] != fingerprints(a)[0]


def test_arrival_stages_persist(tmp_path):
    tr = dataset([[i, i] for i in range(6)], np.arange(6.0))
    va = dataset([[10 + i, 0] for i in range(3)], np.arange(3.0), role="validation")
    tr1, va1, info = mark_arrivals(tr, va, None)
    assert info["first"] and info["stage"] == 0 and not tr1.new.any() and not tr1.group.any()
    write_arrivals(info, tmp_path)
    # Round 2: two new training rows and one new validation row, delivered in another order.
    tr2 = dataset([[20, 20], [5, 5], [0, 0], [21, 21], [1, 1], [2, 2], [3, 3], [4, 4]], np.r_[20.0, 5, 0, 21, 1, 2, 3, 4])
    va2 = dataset([[10, 0], [99, 0], [11, 0], [12, 0]], [0.0, 7.0, 1.0, 2.0], role="validation")
    tr2, va2, info2 = mark_arrivals(tr2, va2, tmp_path)
    assert info2["changed"] and info2["stage"] == 1
    assert tr2.new.tolist() == [True, False, False, True, False, False, False, False]
    assert va2.new.tolist() == [False, True, False, False] and va2.group.tolist() == [0, 1, 0, 0]
    state2 = tmp_path / "s2"
    write_arrivals(info2, state2)
    # Round 3: the same data again -> same stage, the stage's rows stay "new".
    tr3, va3, info3 = mark_arrivals(tr2, va2, state2)
    assert not info3["changed"] and info3["stage"] == 1 and tr3.new.sum() == 2 and va3.new.sum() == 1


def test_unchanged_files_are_recognised_without_reading_rows(tmp_path):
    """The record keeps the digests of the two data files; a round with the same files gets the stage and the
    stored record back without a row being read, and any change of a file sends the round to mark_arrivals."""
    from rsi.strategy.arrivals import file_digests, read_state, unchanged
    files = {"train": tmp_path / "train.jsonl", "validation": tmp_path / "validation.jsonl"}
    files["train"].write_text("row 1 | row 2", encoding="utf-8")
    files["validation"].write_text("row 9", encoding="utf-8")
    digests = file_digests(files)
    assert set(digests) == {"train", "validation"} and digests == file_digests(files)
    tr = dataset([[i, i] for i in range(6)], np.arange(6.0))
    va = dataset([[10 + i, 0] for i in range(3)], np.arange(3.0), role="validation")
    _, _, info = mark_arrivals(tr, va, None, digests)
    state = tmp_path / "state"
    write_arrivals(info, state)
    assert unchanged(None, digests) is None                              # first round: nothing recorded
    quick = unchanged(state, digests)
    assert quick["stage"] == 0 and not quick["changed"] and quick["state_found"] and quick["quick"]
    assert np.array_equal(quick["record"]["hashes"], info["record"]["hashes"])
    again = tmp_path / "state2"
    write_arrivals(quick, again)                                         # the brief round stores the same record
    assert read_state(again)["meta"] == read_state(state)["meta"]
    files["train"].write_text("row 1 | row 2 | row 3", encoding="utf-8")   # new data: digests differ
    assert unchanged(state, file_digests(files)) is None
    assert unchanged(state, {"train": digests["train"]}) is None         # a split is missing
    plain = tmp_path / "state3"
    write_arrivals(mark_arrivals(tr, va, None)[2], plain)                # a record written without digests
    assert unchanged(plain, digests) is None


# ------------------------------------------------------------------ notebook

def test_notebook_ids_citations_merge_and_persist(tmp_path):
    book = Notebook(max_entries=3, max_bytes=4000)
    n1 = book.add("jump drift", "branch", "new err -30%", gain=0.3, round_index=1, stage=1)
    n2 = book.add("mild", "plain", "+1%", gain=0.01, round_index=2, stage=1)
    assert (n1, n2) == ("N1", "N2")
    assert book.cite(["N1", "N9", "2"], round_index=3, step="plan", choice=["branch"]) == ["N1", "N2"]
    book.add("jump drift", "branch", "new err -10%", gain=0.1, round_index=4, stage=2)
    book.add("skew", "derived_branch", "-5%", gain=0.05, round_index=5, stage=2)  # 4 entries > 3: merge
    labels = book.ids()
    assert len(labels) == 3 and "N1" in labels and "N3" not in labels
    merged = book.get("N1")
    assert merged["merged"] == 2 and merged["gain"] == pytest.approx(0.2) and 3 in merged["cited_by"]
    book.settle(3, {"selected": "branch"})
    book.save(tmp_path)
    again = Notebook.load(tmp_path)
    assert again.ids() == labels and again.next_id == 5 and again.citations[0]["outcome"] == {"selected": "branch"}
    assert all(len(line) < 200 for line in again.render(300))


def test_notebook_byte_limit():
    book = Notebook(max_entries=50, max_bytes=1500)
    for i in range(30):
        book.add(f"symptom {i}", f"action {i}", "x" * 100, gain=i / 100, round_index=i)
    assert len(json.dumps(book.to_dict()).encode()) <= 1500
    assert book.get("N30") is not None  # the largest effects are kept


# ------------------------------------------------------------------ model interaction

def test_parse_reply_variants():
    assert parse_reply('{"a":1}') == {"a": 1}
    assert parse_reply('```json\n{"a":2}\n```') == {"a": 2}
    assert parse_reply('<think>x</think> ok {"a":3} done') == {"a": 3}
    assert parse_reply("<think>unclosed {\"a\":4}") is None
    assert parse_reply("no json") is None


TOOLS = {"plain": FakeTool("plain"), "new_weight": FakeTool("new_weight", ["low_new_share", "new_device"]),
         "derived_branch": FakeTool("derived_branch", ["skewed_features"])}


def test_plan_bad_json_runs_default_and_respects_limits():
    model = MockModel(replies=["sorry, I cannot answer in JSON"])
    report = {"task": "regression", "metric": "rmse", "stage": 1, "rows": {}, "evidence": "weak", "tier": "jump",
              "drift_ratio": 3.0, "flags": ["skewed_features"], "parent": {}}
    plan = plan_experiments(model, report, Notebook(), TOOLS, round_index=2, max_output_tokens=150)
    assert plan["source"] == "default" and plan["experiments"] == [{"tool": "derived_branch", "params": {}}]
    options = model.requests[0]["options"]
    assert options == {"max_tokens": 150, "temperature": 0, "enable_thinking": False}
    assert sum(len(m["content"]) for m in model.requests[0]["messages"]) <= B.thresholds()["prompt_chars"]
    assert plan["call"]["call_id"] == "mock-call-1"


def test_plan_valid_reply_is_checked():
    reply = {"hypothesis": "new rows are rare", "experiments": [{"tool": "plain"}, {"tool": "nope"},
             {"tool": "new_weight", "params": {"epochs": 3}}], "notes": ["N1", "N7"]}
    book = Notebook()
    book.add("rare", "new_weight", "ok", gain=0.1)
    plan = plan_experiments(MockModel(replies=[json.dumps(reply)]), {"flags": [], "task": "regression", "metric": "rmse",
                            "stage": 0, "rows": {}, "evidence": "strong", "tier": "mild", "parent": {}}, book, TOOLS)
    assert plan["source"] == "model" and plan["experiments"] == [{"tool": "new_weight", "params": {"epochs": 3}}]
    assert plan["notes"] == ["N1"] and any("unknown tool" in p for p in plan["problems"])


def test_default_experiment_without_flags():
    assert default_experiment({"flags": []}, TOOLS) == [{"tool": "new_weight", "params": {}}]


# ------------------------------------------------------------------ diagnose

def rows(n, rng, skew=False, regime=False):
    x = rng.normal(size=(n, 4))
    if skew:
        x[:, 0] = np.exp(rng.normal(0, 3, n))
    if regime:
        x[:, 1] = rng.choice([0.0, 10.0, 20.0], n) + rng.normal(0, 0.01, n)
    return x


def test_diagnose_fields_tier_and_flags():
    B.use(core=FakeCore())
    try:
        rng = np.random.default_rng(0)
        x = rows(400, rng, skew=True, regime=True)
        x[380:, 2:] += 6.0  # new device: far from the old training rows
        y = np.r_[np.full(380, 100.0), np.full(20, 300.0)] + rng.normal(0, 5, 400)
        new = np.r_[np.zeros(380, bool), np.ones(20, bool)]
        tr = dataset(x, y, new=new, group=new.astype(int))
        vy = np.r_[np.full(100, 100.0), np.full(40, 300.0)]
        vnew = np.r_[np.zeros(100, bool), np.ones(40, bool)]
        vx = rows(140, rng)
        vx[100:, 2:] += 6.0
        va = dataset(vx, vy, role="validation", new=vnew, group=vnew.astype(int))
        started = time.perf_counter()
        rep = diagnose(state(bias=100.0), tr, va, REG, [], Notebook(),
                       thresholds=dict(B.thresholds(), regime_rule="legacy"))  # the legacy regime flag is pinned
        assert time.perf_counter() - started < 5
        assert rep["evidence"] == "strong" and rep["tier"] == "jump" and rep["drift_ratio"] > 1.5
        for flag in ("skewed_features", "regime_columns", "new_device", "low_new_share", "temporal_drift",
                     "one_sided_error"):
            assert flag in rep["flags"], flag
        assert rep["novelty"]["ratio"] > 1.5
        assert rep["regimes"]["columns"] == [1] and rep["parent"]["new_error"] > rep["parent"]["old_error"]
        assert set(rep["life_segments"]) == {"low", "mid", "high"} and rep["target"]["new"][1] > 250
        # Few new validation rows: weak evidence; no new rows: mild tier.
        va.new[:] = False
        va.new[-5:] = True
        assert diagnose(state(bias=100.0), tr, va, REG, [], Notebook())["evidence"] == "weak"
        va.new[:] = False
        assert diagnose(state(bias=100.0), tr, va, REG, [], Notebook())["tier"] == "mild"
        # Same distribution for the new rows: no new_device flag.
        tr.x[380:, 2:] -= 6.0
        assert "new_device" not in diagnose(state(bias=100.0), tr, va, REG, [], Notebook())["flags"]
    finally:
        B.use()


def test_weak_gains_flag():
    B.use(core=FakeCore())
    try:
        tr = dataset(np.ones((10, 2)) * np.arange(10)[:, None], np.ones(10))
        va = dataset(np.ones((5, 2)), np.ones(5), role="validation")
        hist = [{"kind": "experiment", "best_gain": 0.001}, {"kind": "experiment", "best_gain": 0.0}]
        rep = diagnose(state(bias=1.0), tr, va, REG, hist, Notebook())
        assert "weak_gains" in rep["flags"] and rep["new_tool_trigger"]
    finally:
        B.use()


def test_regime_scan_ignores_continuous():
    rng = np.random.default_rng(1)
    assert regime_scan(rng.normal(size=(500, 3)))["columns"] == []


# ------------------------------------------------------------------ race

def test_race_includes_plain_budget_and_holdout():
    from rsi.core.types import TrainPlan
    fake = FakeCore()
    B.use(core=fake)
    try:
        new = np.r_[np.zeros(20, bool), np.ones(8, bool)]
        tr = dataset(np.zeros((28, 2)), np.r_[np.full(20, 1.0), np.full(8, 3.0)], new=new)
        va = dataset(np.zeros((6, 2)), np.r_[1.0, 1, 1, 3, 3, 3], role="validation", new=[0, 0, 0, 1, 1, 1])
        plans = [TrainPlan(tool="new_weight", params={"shift": 1.0}, sample_weight=np.ones(28)),
                 TrainPlan(tool="broken", params={"fail": True})]
        out = race(state(bias=1.0), tr, va, REG, plans, budget_s=100)
        names = [r["name"] for r in out]
        assert names == ["parent", "plain", "new_weight", "broken"]
        nw = out[2]
        assert nw["qualified"] and nw["error"]["new"] == pytest.approx(1.0) and nw["holdout"] == pytest.approx(1.0)
        assert out[0]["holdout"] == pytest.approx(2.0)
        assert not out[3]["ok"] and "tool failed" in out[3]["error_text"]
        # Holdout trainings saw fewer rows than the full ones.
        assert (("new_weight", 26) in fake.trained) and (("new_weight", 28) in fake.trained)
        # Budget: after the first plan, the second one is skipped.
        clock = iter(range(0, 1000, 50))
        out = race(state(bias=1.0), tr, va, REG, plans[:1], budget_s=60, holdout=False, clock=lambda: next(clock))
        assert out[2]["error_text"] == "skipped: compute budget"
    finally:
        B.use()


def test_prompt_keeps_relevant_notes_with_full_toolbox():
    """A-like report with the real 17-tool registry: listed tools are plain + matching + <= 3 general ones,
    the most relevant notes stay in the 2,000-character prompt and the plan can cite them."""
    from rsi.tools import registry
    from rsi.strategy.llm import listed_tools
    tools = registry()
    report = {"task": "classification", "metric": "macro_f1", "stage": 2, "evidence": "weak", "tier": "mild",
              "rows": {"train": 445, "validation": 1244, "new_train": 40, "new_validation": 13}, "drift_ratio": 1.2,
              "flags": ["skewed_features", "confusion_pair", "class_imbalance"], "parent": {"metric": 0.74},
              "recent": [{"round": 1, "tools": ["plain", "class_balance"], "selected": "class_balance", "best_gain": 0.004}]}
    listed = listed_tools(report, tools)
    general = [n for n in listed if not tools[n].symptoms and n != "plain"]
    assert listed[0] == "plain" and len(general) <= 3
    assert all(set(tools[n].symptoms) & set(report["flags"]) for n in listed if tools[n].symptoms)
    book = Notebook()
    for i in range(12):
        book.add(f"unrelated {i}", "widen", "x" * 60, gain=0.01, flags=["capacity_limited"])
    book.add("pair confusion", "confusion_pair", "macro F1 +2%", gain=0.02, flags=["confusion_pair"])
    model = MockModel()
    plan = plan_experiments(model, report, book, tools, round_index=3)
    messages = model.requests[0]["messages"]
    content = messages[1]["content"]
    assert sum(len(m["content"]) for m in messages) <= 2000
    assert "N13 pair confusion" in content and json.loads(content)["notes"][0].startswith("N13")
    assert plan["notes"] == ["N13"] and plan["source"] == "model"
