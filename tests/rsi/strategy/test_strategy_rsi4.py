"""rsi-4 package 1 (strategy layer): one ranking formula with a real holdout term for history candidates, the
jump-tier new-row floor, gains on the ranked basis with caution notes, the same-stage retry, the choice-prompt
shrink loop, platform checks with missing values and one candidate, and the new-row check-up fields."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from rsi.harness import submission
from rsi.strategy import backend as B
from rsi.strategy.decide import check_value, choose, consistent, decide
from rsi.strategy.llm import MockModel, choose_messages
from rsi.strategy.notebook import MAX_CAUTIONS, Notebook
from strategy_fakes import CLS, REG, entry

TH = json.loads((Path(B.__file__).resolve().parents[2] / "configs/rsi/calibration/K8.json").read_text(encoding="utf-8"))  # rsi-3 (K8), complete config
JUMP_MEDIUM = {"tier": "jump", "evidence": "medium", "flags": [], "drift_ratio": 3.0, "rows": {"new_validation": 14}}


def cls(name, kind="train", *, new, old, all_=None, holdout=None, holdout_rows=None, n_new=14):
    """Classification race entry: metric = macro F1, error = error rate taken as 1 - metric."""
    e = entry(name, kind, new=new, old=old, all_=all_, holdout=holdout, task=CLS)
    e["error"] = {k: 1.0 - v["metric"] for k, v in e["metrics"].items()}
    e["metrics"]["new"]["n"] = n_new
    if holdout_rows is not None:
        e["holdout_rows"] = holdout_rows
    return e


# ------------------------------------------------------------------ 1.1 ranking consistency

@pytest.mark.parametrize("th,rep", [
    (TH, JUMP_MEDIUM),                                                   # K8 jump tier
    (dict(TH, mild_rank="medium"), dict(JUMP_MEDIUM, tier="mild", drift_ratio=1.0)),  # ranking alone, no jump floor
])
def test_candidate_without_holdout_and_worse_new_rows_is_not_eligible(th, rep):
    # Review counterexample: parent new F1 0.8, a history artifact and a new tool at F1 0.4 without a holdout
    # term, same old rows. The old formula returned -0.4/0.8 = -0.5 for them, below the parent's 0.0: top.
    parent = cls("parent", "parent", new=0.8, old=0.9, holdout=0.2, holdout_rows=8)
    plain = cls("plain", new=0.8, old=0.9, holdout=0.2)
    history = cls("history:old", "history", new=0.4, old=0.9)
    tool = cls("new_t", new=0.4, old=0.9)
    d = decide([parent, plain, history, tool], rep, CLS, th)
    assert d["parent_rank"] == pytest.approx(1.0)
    assert d["top"] is None and d["eligible"] == []
    assert "history:old" in d["gated"] and "new_t" in d["gated"]
    if rep["tier"] == "mild":
        assert d["ranks"] == {} and d["gated"]["history:old"] == "not better than the parent"


@pytest.mark.parametrize("history_holdout", [None, 0.125, 0.0])
def test_a_drift_style_plain_ranks_ahead_of_history(history_holdout):
    # A drift round 8 shape: plain and history equal on new rows (F1 0.927273), plain better on old rows and with
    # zero holdout error. Plain must come first whether the history artifact has no holdout term, a worse one or
    # an equal one (measured on the race's holdout rows).
    parent = cls("parent", "parent", new=0.829545, old=0.97, holdout=0.25, holdout_rows=8)
    plain = cls("plain", new=0.927273, old=0.974456, holdout=0.0)
    history = cls("history:art", "history", new=0.927273, old=0.970234, holdout=history_holdout)
    d = decide([parent, plain, history], JUMP_MEDIUM, CLS, TH)
    assert d["eligible"][0] == "plain" and d["top"] == "plain"
    assert d["ranks"]["plain"] < d["parent_rank"] == pytest.approx(1.0)
    # New-row ratio (1 - 0.927273) / (1 - 0.829545); plain's holdout 0 floored at half a holdout row (1/16).
    new_ratio = (1 - 0.927273) / (1 - 0.829545)
    assert d["ranks"]["plain"] == pytest.approx(0.5 * new_ratio + 0.5 * (1 / 16) / 0.25)
    if history_holdout is None:
        assert d["no_holdout"] == ["history:art"] and d["ranks"]["history:art"] == pytest.approx(new_ratio)


def test_missing_holdout_is_ordered_after_candidates_with_one():
    # The no-holdout tool has the lowest value (new ratio alone) but goes after both candidates with a holdout term.
    parent = entry("parent", "parent", new=100.0, old=10.0, holdout=50.0)
    plain = entry("plain", new=90.0, old=10.0, holdout=45.0)
    tool = entry("l2sp", new=80.0, old=10.0, holdout=30.0)
    lone = entry("new_x", new=50.0, old=10.0)
    d = decide([parent, plain, tool, lone], JUMP_MEDIUM, REG, TH)
    assert d["ranks"]["new_x"] == pytest.approx(0.5) and d["ranks"]["new_x"] < d["ranks"]["l2sp"]
    assert d["eligible"] == ["l2sp", "plain", "new_x"]


def test_history_entry_gets_holdout_from_the_race_rows():
    from rsi.strategy.race import history_entry
    from strategy_fakes import FakeCore, dataset, state
    B.use(core=FakeCore())
    try:
        val = dataset([[0, 0]] * 4, [1.0, 1.0, 2.0, 2.0], role="validation", new=[False, False, True, True])
        hold = dataset([[0, 0]] * 3, [3.0, 3.0, 3.0])
        e = history_entry("history:a", "a", state(bias=1.0), val, REG, hold)
    finally:
        B.use()
    assert e["holdout"] == pytest.approx(2.0) and e["holdout_metric"] == pytest.approx(2.0) and e["holdout_rows"] == 3


# ------------------------------------------------------------------ 1.2 jump-tier floor

@pytest.mark.parametrize("rule", ["tradeoff", "gain"])
def test_jump_tier_needs_better_new_rows(rule):
    # New rows 10 % worse, holdout far better: the blended value 0.5 * 1.1 + 0.5 * 0.2 = 0.65 beats the parent,
    # but the jump tier now requires a new-row gain > 0 under both rules.
    parent = entry("parent", "parent", new=100.0, old=10.0, holdout=50.0)
    cand = entry("new_weight", new=110.0, old=10.0, holdout=10.0)
    d = decide([parent, cand], JUMP_MEDIUM, REG, dict(TH, jump_rule=rule))
    assert d["top"] is None and "jump tier floor" in d["gated"]["new_weight"]


# ------------------------------------------------------------------ 1.3 gains and cautions

def test_gain_follows_the_ranked_basis():
    # Mild tier, strong evidence, K8 mild_rank strong: ranked by new rows. The winner improves new rows and
    # worsens all rows; the round's gain is recorded on the new rows, so it is positive.
    parent = entry("parent", "parent", new=49.358465, old=40.0, all_=44.191287)
    heavy = entry("new_weight[strong]", tool="new_weight", new=48.677718, old=41.0, all_=44.56179)
    rep = {"tier": "mild", "evidence": "strong", "flags": [], "drift_ratio": 1.0, "rows": {"new_validation": 40}}
    d = decide([parent, heavy], rep, REG, TH)
    assert d["tier"] == "mild" and d["basis"] == "new" and d["top"] == "new_weight[strong]"
    run = submission.RoundRun.__new__(submission.RoundRun)
    run.B = B
    assert run.gain(heavy, parent, d["basis"]) == pytest.approx((49.358465 - 48.677718) / 49.358465)
    assert run.gain(heavy, parent, "all") < 0


def test_caution_lines_are_bounded_and_rendered():
    book = Notebook()
    book.add("drift", "plain", "ok", gain=0.01, round_index=1)
    for r in range(1, 10):
        book.caution(r, [("new_weight", "blocked old-row error +9.0% exceeds +5.0% " * 3)] * 5)
    assert len(book.cautions) == MAX_CAUTIONS and all(len(c["line"]) <= 160 for c in book.cautions)
    assert book.cautions[-1]["line"].startswith("R9 new_weight: blocked") and "(+2 more)" in book.cautions[-1]["line"]
    lines = book.render(600)
    assert lines[0].startswith("N1") and lines[-1].startswith("caution R9")
    assert sum(len(x) for x in lines) <= 600
    again = Notebook.from_dict(json.loads(json.dumps(book.to_dict())))
    assert again.cautions == book.cautions and book.caution(10, []) is None


# ------------------------------------------------------------------ 1.4 same-stage retry

def test_retry_info_once_per_stage():
    kept = {"round": 3, "stage": 1, "kind": "experiment", "selected": "parent", "tools": ["plain", "new_weight", None]}
    info = submission.RoundRun.retry_info([kept])
    assert info["tried"] == ["new_weight"] and info["after_round"] == 3
    assert submission.RoundRun.retry_info([kept, dict(kept, round=4, retry=True)]) is None
    assert submission.RoundRun.retry_info([dict(kept, selected="plain"), dict(kept, round=4)]) is None  # adopted
    assert submission.RoundRun.retry_info([dict(kept, kind="confirm")]) is None


PACK = Path(__file__).resolve().parents[3] / "data" / "raw" / "official_1_0_4" / "B"


def stage_state(tmp, rnd):
    """A state that knows every row, the last 40 training and 5 validation rows as stage 1."""
    from rsi.core import load_model, load_rows, task_info
    from rsi.strategy import mark_arrivals, write_arrivals
    parent = load_model(rnd.parent.root)
    task = task_info(rnd.task, parent.meta)
    train = load_rows(Path(rnd.data.train_path), task, "train")
    val = load_rows(Path(rnd.data.validation_path), task, "validation")
    known_t, known_v = np.ones(len(train.y), bool), np.ones(len(val.y), bool)
    known_t[-40:], known_v[-5:] = False, False
    first = tmp / "s0"
    write_arrivals(mark_arrivals(B.subset(train, known_t), B.subset(val, known_v), None)[2], first)
    _, _, info = mark_arrivals(train, val, first)
    assert info["changed"] and info["stage"] == 1
    folder = tmp / "s1"
    write_arrivals(info, folder)
    return folder


def test_same_stage_retry_round_runs_one_experiment(tmp_path, monkeypatch):
    from test_strategy_harness import FakeRound
    monkeypatch.setenv("RSI_WORKSPACE", str(tmp_path / "workspace"))
    rnd = FakeRound(tmp_path, MockModel(), round_index=4)
    state = stage_state(tmp_path, rnd)
    log = [{"round": 3, "stage": 1, "kind": "experiment", "selected": "parent", "tools": ["plain", "new_weight"]}]
    (state / "rsi").mkdir(exist_ok=True)
    (state / "rsi" / "log.json").write_text(json.dumps({"version": 1, "rounds": log}), encoding="utf-8")
    rnd.state_path = str(state)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert config["kind"] == "experiment" and config["retry"]["tried"] == ["new_weight"]
    assert "new_weight" in rnd.model_fn.requests[0]["messages"][1]["content"].split('"retry"')[1][:200]
    assert rnd.record["model_call_ids"]
    # The next round of the same stage confirms as before (the retry is used up).
    saved = json.loads((Path(rnd.saved[-1]) / "rsi" / "log.json").read_text(encoding="utf-8"))["rounds"]
    assert saved[-1]["retry"] is True
    if saved[-1]["selected"] == "parent":
        work2 = tmp_path / "next"
        work2.mkdir()
        rnd2 = FakeRound(work2, MockModel(), state_path=Path(rnd.saved[-1]), round_index=5)
        submission.train(rnd2)
        assert rnd2.record["configuration"]["kind"] == "confirm" and len(rnd2.record["model_call_ids"]) == 1


# ------------------------------------------------------------------ 1.5 choice prompt shrink loop

def test_choose_prompt_shrink_terminates_with_long_unavailable_list():
    decision = {"tier": "jump", "evidence": "weak", "metric": "rmse", "eligible": ["a", "b"],
                "blocked": {f"history:{'x' * 60}-{i}": "r" for i in range(40)}, "gated": {}, "flags": []}
    options = [{"name": n, "tool": n, "new": 1.0, "old": 2.0, "all": 1.5, "rank": i + 1} for i, n in enumerate("ab")]
    messages = choose_messages(options, decision, Notebook(), 300)  # notes empty, limit below the minimum
    payload = json.loads(messages[1]["content"])
    assert len(payload["unavailable"]) == 83 and payload["unavailable"].endswith("...")
    assert [o["name"] for o in payload["options"]] == ["a", "b"]


# ------------------------------------------------------------------ 1.6 platform checks

def platform(remote, local, top_first=True):
    return {"parent_artifact_id": "art-parent", "metric": "rmse",
            "submitted": {n: {"artifact_id": f"art-{n}", "summary": {"metrics": {} if v is None else {"rmse": v}}}
                          for n, v in remote.items()},
            "local": local, "history": {}, "options": {}}


def two_eligible():
    parent = entry("parent", "parent", new=10.0, old=10.0)
    return decide([parent, entry("plain", new=9.0, old=9.0), entry("l2sp", new=9.5, old=9.5)],
                  {"tier": "mild", "evidence": "strong", "flags": [], "rows": {"new_validation": 40}},
                  REG, dict(TH, max_submit=2))


def test_missing_parent_value_is_an_anomaly():
    assert not consistent(10.0, None, TH) and not consistent(None, 10.0, TH) and consistent(10.0, 10.0, TH)
    assert "missing" in check_value("parent", "rmse", 10.0, None, TH)
    assert check_value("parent", "rmse", 10.0, 10.0, TH) is None


def test_missing_top_candidate_value_keeps_parent():
    d = two_eligible()
    assert d["eligible"] == ["plain", "l2sp"]
    out = choose(MockModel(), d, platform({"plain": None, "l2sp": 9.5}, {"plain": 9.0, "l2sp": 9.5}), calls=[])
    assert out["selected"] == "parent" and "missing" in out["anomalies"][0] and "top candidate" in out["reason"]


def test_second_candidate_mismatch_does_not_void_the_top():
    d = two_eligible()
    out = choose(MockModel(), d, platform({"plain": 9.0, "l2sp": 12.0}, {"plain": 9.0, "l2sp": 9.5}), calls=[])
    assert out["selected"] == "plain" and out["options"] == ["plain"] and out["excluded"] == ["l2sp"]
    assert out["anomalies"] and "left out after a platform anomaly: l2sp" in out["reason"]


def test_k9_is_k8_with_one_submission():
    root = Path(B.__file__).resolve().parents[2] / "configs" / "rsi" / "calibration"
    k8 = json.loads((root / "K8.json").read_text(encoding="utf-8"))
    k9 = json.loads((root / "K9.json").read_text(encoding="utf-8"))
    assert dict(k8, **k9) == dict(k8, max_submit=1) and set(k9) <= set(k8) and k9["max_submit"] == 1
    d = decide([entry("parent", "parent", new=10.0, old=10.0), entry("plain", new=9.0, old=9.0),
                entry("l2sp", new=9.5, old=9.5)], {"tier": "mild", "evidence": "strong", "flags": [],
                                                    "rows": {"new_validation": 40}}, REG, dict(TH, **k9))
    assert d["submit"] == ["plain"]


# ------------------------------------------------------------------ 1.10 / 1.11 check-up

def test_checkup_new_row_fields_and_share_flag():
    from rsi.strategy.diagnose import diagnose, prompt_view
    from strategy_fakes import FakeCore, dataset, state
    rng = np.random.default_rng(0)
    n = 100
    new_t = np.zeros(n, bool)
    new_t[-12:] = True  # 12 % new training rows: inside 10-15 %
    train = dataset(rng.normal(size=(n, 2)), rng.normal(size=n), new=new_t, group=new_t.astype(int))
    new_v = np.zeros(30, bool)
    new_v[-6:] = True
    val = dataset(rng.normal(size=(30, 2)), np.linspace(0, 3, 30), role="validation", new=new_v,
                  group=new_v.astype(int))
    B.use(core=FakeCore())
    try:
        report = diagnose(state(bias=1.0), train, val, REG, [], Notebook(), thresholds=TH)
        few = diagnose(state(bias=1.0), train, dataset(val.x, val.y, "validation", new=np.r_[np.zeros(26, bool),
                       np.ones(4, bool)], group=val.group), REG, [], Notebook(), thresholds=TH)
    finally:
        B.use()
    assert "low_new_share" in report["flags"]
    new = report["new_rows"]
    assert new["rows"] == 6 and set(new["life_segments"]) == {"low", "mid", "high"} and "spearman_vs_target" in new["residual"]
    assert new["life_segments"]["low"] is None  # all six new rows sit in the top target segment
    view = prompt_view(report)
    assert view["new_rows"]["rows"] == 6 and "segments" in view["new_rows"]
    assert few["new_rows"] is None and "new_rows" not in prompt_view(few)


def test_checkup_new_row_confusion_pair():
    from rsi.strategy.diagnose import new_row_scan
    from strategy_fakes import dataset
    val = dataset(np.zeros((8, 2)), [0, 0, 1, 1, 1, 1, 2, 2], role="validation",
                  new=[False, False, True, True, True, True, True, True])
    probs = np.eye(3)[[0, 0, 1, 2, 2, 2, 1, 1]]  # new rows: 1 -> 2 three times, 2 -> 1 twice

    class Core:
        def evaluate(self, model, data, task, mask=None):
            return {"metric": 0.5, "n": int(np.sum(mask)) if mask is not None else len(data.y)}
    B.use(core=Core())
    try:
        out = new_row_scan(None, val, CLS, np.asarray(val.new), probs)
    finally:
        B.use()
    assert out["rows"] == 6 and out["confusion"]["pair"] == ["q", "r"] and out["confusion"]["errors"] == 5


# ------------------------------------------------------------------ seeds and extension count

def test_plain_seed_and_reported_seed():
    from rsi.core.types import TrainPlan
    from rsi.strategy.race import plain_plan, shuffle_seed
    from strategy_fakes import state
    assert plain_plan().seed == 0
    parent = state()
    parent.meta["seed"] = 42
    assert shuffle_seed(TrainPlan(tool="plain", params={}), parent) == 42
    assert shuffle_seed(TrainPlan(tool="plain", params={}, seed=7), parent) == 7


def test_check_state_counts_extension_parameters():
    from dataclasses import replace
    from rsi.strategy.race import check_state
    from strategy_fakes import state
    parent = state()
    big = {"spec": {}, "params": {"w": np.zeros((400, 250))}, "fixed": {}}
    child = replace(state(steps=20), extension=big)
    assert "parameter count outside 1..99,999" in check_state(child, parent)
    small = {"spec": {}, "params": {"w": np.zeros((4, 2))}, "fixed": {"m": np.zeros(3)}}
    assert check_state(replace(state(steps=20), extension=small), parent) == []
