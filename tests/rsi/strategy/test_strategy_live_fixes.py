"""Fixes from the live 27B run (official A, drift stream, 2026-11-26).

Round 3 recorded "+0.7% macro_f1 gain" for a measured new-row macro_f1 of 0.520 -> 0.787 (logged gain 0.5128);
round 8 wrote "+51.3%" for a logged gain of 0.1127. Also in round 8 a model-written tool passed post=['replay_mix'],
failed in its child with "AttributeError: 'str' object has no attribute 'get'", and the repair call returned the same
code. These tests cover the program-measured numbers in the choice prompt and the record reason, actionable plan
errors that reach the repair prompt, and thresholds disabled_tools inside model-written tools.
"""
import ast
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from rsi.core import load_model, load_rows, task_info, train
from rsi.core.training import FREEZABLE
from rsi.core.types import BranchSpec, TaskInfo, TrainPlan
from rsi.harness import submission
from rsi.strategy import Notebook, backend as B
from rsi.strategy.llm import MockModel, choose_messages, code_api, code_messages, mock_reply, parse_code
from rsi.strategy.newtool import ToolLimits, plan_problem, run_tool, structure_problems, tool_api
from test_strategy_harness import FakeRound, weak_state

ROOT = Path(__file__).resolve().parents[3]
PACK_A = ROOT / "data" / "raw" / "official_1_0_4" / "A"
A_TASK = {"task": "classification", "metric": "macro_f1", "metric_direction": "higher"}
PRODUCTION = json.loads((ROOT / "configs" / "rsi" / "thresholds.json").read_text(encoding="utf-8"))["disabled_tools"]


@pytest.fixture()
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_WORKSPACE", str(tmp_path / "workspace"))
    return tmp_path


@pytest.fixture(scope="module")
def a_rows():
    """Parent of official A and every tenth training row (classification, all classes present)."""
    parent = load_model(PACK_A)
    task = task_info(A_TASK, parent.meta)
    rows = load_rows(PACK_A / "public" / "train.jsonl", task, "train")
    return parent, B.subset(rows, np.arange(len(rows.y)) % 10 == 0)


# ------------------------------------------------------------------ problem 1: measured numbers

class Run(submission.RoundRun):
    """RoundRun with only what the measurement helpers read."""

    def __init__(self, task):
        self.B, self.task = B, task


def entry(name, task, **metric):
    metrics = {k: {"metric": v} for k, v in metric.items()}
    return {"name": name, "metrics": metrics, "loss": {k: -v if task.higher_is_better else v for k, v in metric.items()}}


def test_round3_numbers_in_the_choice_field_and_the_record_line():
    task = TaskInfo("classification", "macro_f1", True, [], [])
    parent = entry("parent", task, new=0.52, old=0.965556, all=0.93503)     # live round 3, rounded as recorded
    cand = entry("confusion_pair", task, new=0.786667, old=0.959155, all=0.960567)
    run = Run(task)
    assert round(run.gain(cand, parent, "new"), 4) == 0.5128                # the gain the state log recorded
    assert run.vs_parent(cand, parent, "new") == "+51.3% new"
    assert run.measured_line(cand, parent, "new") == ("Measured on new rows: macro_f1 0.520 -> 0.787 "
                                                       "(gain +51.3% vs parent); all rows 0.935 -> 0.961.")
    assert run.vs_parent(cand, parent, "all") == "+2.7% all"
    # Without new-row values the logged gain falls back to all rows, and so do both texts.
    bare = [dict(e, metrics={"all": e["metrics"]["all"]}, loss={"all": e["loss"]["all"]}) for e in (parent, cand)]
    assert run.vs_parent(bare[1], bare[0], "new") == "+2.7% all"
    assert run.measured_line(bare[1], bare[0], "new") == ("Measured on all rows: macro_f1 0.935 -> 0.961 "
                                                           "(gain +2.7% vs parent).")
    assert run.vs_parent(dict(cand, metrics={}), parent, "new") is None
    # Lower-is-better metric: a falling rmse is a positive gain, as in the logged gain.
    reg = TaskInfo("regression", "rmse", False, [], [])
    assert Run(reg).vs_parent(entry("c", reg, new=0.9, all=1.0), entry("p", reg, new=1.0, all=1.0), "new") == "+10.0% new"


class OverlongChoice(MockModel):
    """Final-choice reply with an invalid choice (program override) and a free-text reason far over the record limit."""

    def __call__(self, messages, **options):
        receipt = super().__call__(messages, **options)
        if json.loads(messages[-1]["content"]).get("step") == "choose":
            receipt.text = json.dumps({"choice": "no_such_candidate", "reason": "长" * 3000}, ensure_ascii=False)
        return receipt


def test_choice_prompt_and_record_carry_the_logged_gain(work):
    model = OverlongChoice()
    rnd = FakeRound(work, model)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert config["selected"] != "parent" and config["override"]
    prompt = [r for r in model.requests if json.loads(r["messages"][-1]["content"])["step"] == "choose"][0]
    assert "vs_parent" in prompt["messages"][0]["content"]
    options = {o["name"]: o for o in json.loads(prompt["messages"][-1]["content"])["options"]}
    assert all(re.fullmatch(r"[+-]\d+\.\d% (new|all)", o["vs_parent"]) for o in options.values())
    percent, rows = options[config["selected"]]["vs_parent"].split()
    assert float(percent[:-1]) / 100 == pytest.approx(config["gain"], abs=6e-4)
    # The record: the measured line sits before the model's words; the model text is cut, the override is kept.
    reason = rnd.record["reason"]
    head, _, rest = reason.partition("Model choice: ")
    assert f"Measured on {rows} rows: rmse " in head and f"(gain {percent} vs parent)" in head
    assert rest.startswith("长") and "..." in rest and rest.endswith(".") and "Program override:" in rest
    assert len(reason.encode("utf-8")) <= submission.TEXT_LIMIT


def test_choice_prompt_with_measured_field_stays_within_its_limit():
    """Live round 8 shape: four eligible options with vs_parent, a full notebook; the shrink drops notes first."""
    names = ["new_weight[gentle]", "new_weight[strong]", "class_balance", "history:sim-A-r03-c1"]
    options = [{"tool": n.split("[")[0], "new": 0.927273, "old": 0.970234, "all": 0.968352, "name": n, "rank": i + 1,
                "vs_parent": "+11.3% new"} for i, n in enumerate(names)]
    decision = {"tier": "jump", "evidence": "medium", "metric": "macro_f1", "eligible": names,
                "blocked": {"history:sim-A-r01-c1": "old-row error 2.25x exceeds 2x (jump tier)"},
                "gated": {"plain": "not better than the parent", "confusion_pair": "not better than the parent"},
                "flags": ["low_new_share", "temporal_drift", "confusion_pair", "class_imbalance", "weak_gains"]}
    book = Notebook()
    for i in range(12):
        book.add(f"single option available {i}", "select rank 1", "proceeds with the best available choice " * 2,
                 gain=0.05 * i, round_index=i, flags=decision["flags"])
    limit = int(B.thresholds()["prompt_chars"])
    messages = choose_messages(options, decision, book, limit)
    payload = json.loads(messages[1]["content"])
    assert sum(len(m["content"]) for m in messages) <= limit
    assert [o["name"] for o in payload["options"]] == names and all(o["vs_parent"] for o in payload["options"])


# ------------------------------------------------------------------ problem 2: model-written tools

ROUND8_CODE = """def train_tool(parent, train, api):
    n = len(train.y)
    w = api.np.ones(n)
    w[train.new] = 3.0
    cw = api.np.ones(max(train.y) + 1)
    cw[0] = 1.5
    cw[1] = 1.5
    plan = api.TrainPlan(
        tool='confusion_focal_replay',
        params={},
        epochs=8,
        sample_weight=w,
        class_weight=cw,
        loss={'kind': 'focal', 'gamma': 2.0},
        post=['replay_mix']
    )
    return api.train(parent, train, plan)
"""  # the live round-8 reply (and its unchanged repair)
REPLAY_MIX = "post[0] must be a dict such as {'op': 'interpolate', 'alphas': [0.5, 1.0]}; got 'replay_mix'"


def test_malformed_plans_get_actionable_errors(a_rows):
    parent, rows = a_rows
    n, k = len(rows.y), len(parent.meta["classes"])
    cases = [
        ({"post": ["replay_mix"]}, REPLAY_MIX),
        ({"post": [{"op": "replay_mix"}]}, "unknown post operation 'replay_mix' in post[0]; supported: 'interpolate'"),
        ({"loss": "focal"}, "loss must be a dict such as {'kind': 'default'}"),
        ({"loss": {"kind": "asymmetric"}}, "'asymmetric' is not allowed for classification; allowed: default, focal"),
        ({"sample_weight": np.ones(n - 1)},
         f"sample_weight has shape ({n - 1},); it needs one weight per training row, length len(train.y) = {n}"),
        ({"class_weight": np.ones(k + 1)},
         f"class_weight has shape ({k + 1},); it needs one weight per class, length len(parent.meta['classes']) = {k}"),
    ]
    for fields, message in cases:
        with pytest.raises(ValueError) as caught:
            train(parent, rows, TrainPlan(tool="t", params={}, epochs=1, **fields))
        assert message in str(caught.value), fields


def test_round8_post_error_reaches_the_repair_prompt(tmp_path, monkeypatch):
    """Production thresholds: the child reports the actionable error, the repair prompt carries it with the api text
    (post formats documented, structural options of disabled tools left out); the repaired tool runs."""
    monkeypatch.setenv("RSI_WORKSPACE", str(tmp_path / "workspace"))
    th = dict(B.thresholds(), max_submit=4)
    monkeypatch.setattr(B, "thresholds", lambda path=None: dict(th))
    fixed = ROUND8_CODE.replace("post=['replay_mix']", "post=[{'op': 'interpolate', 'alphas': [0.5, 1.0], "
                                                         "'select': 'holdout'}]")
    model = MockModel(code=ROUND8_CODE, repair_code=fixed)
    rnd = FakeRound(tmp_path, model, state_path=weak_state(tmp_path), round_index=8, pack=PACK_A, task=A_TASK,
                    step=(2, 4))
    submission.train(rnd)
    repair = rnd.record["configuration"]["new_tool"]["repair"]
    assert REPLAY_MIX in repair["first_error"] and repair["first_error"].startswith("run: child failed: ValueError")
    request = next(json.loads(r["messages"][1]["content"]) for r in model.requests
                   if json.loads(r["messages"][1]["content"])["step"] == "repair")
    assert REPLAY_MIX in request["error"] and "def train_tool" in request["code"]
    assert "{'op':'interpolate'" in request["api"] and "api.BranchSpec(" not in request["api"]
    assert "widen=" not in request["api"] and repair["outcome"]["ok"]


def documented(text):
    """The dict literals of an api text (post operations and the early-stop dict)."""
    return [ast.literal_eval(m) for m in re.findall(r"\{'[^{}]*\}", text)]


def test_code_api_follows_disabled_tools_and_its_formats_are_accepted(a_rows):
    parent, rows = a_rows
    full, production = code_api([]), code_api(PRODUCTION)
    for option in ("widen=0", "branch=None", "api.BranchSpec(", "derived=[]", "regime_columns=None"):
        assert option in full and option not in production
    assert "api.BranchSpec(" in code_api(["derived_branch"]) and "derived=[]" not in code_api(["derived_branch"])
    assert "regime_columns" not in code_api(["regime_branch"]) and "derived=[]" in code_api(["regime_branch"])
    for text in (full, production):
        literals = documented(text)
        posts = [d for d in literals if "op" in d]
        assert {d["op"] for d in posts} == {"interpolate", "solve_output"}
        stop = next(d for d in literals if "source" in d)
        names = re.search(r"freeze=\(\) of ([\w',]+)", text).group(1).replace("'", "").strip(",").split(",")
        assert set(names) == FREEZABLE
        # The documented formats are what the core accepts (one short training run).
        assert train(parent, rows, TrainPlan(tool="t", params={}, epochs=1, post=posts, early_stop=stop,
                                             freeze=("w1",))).steps_added > 0


ROUND8_REPORT = {  # check-up report of live round 8 as the code prompt sees it (class names replaced)
    "task": "classification", "metric": "macro_f1", "stage": 6, "evidence": "medium", "tier": "jump",
    "rows": {"train": 596, "validation": 204, "new_train": 57, "new_validation": 14}, "drift_ratio": 6.7857,
    "novelty": {"ratio": 1.002}, "flags": ["low_new_share", "temporal_drift", "confusion_pair", "class_imbalance",
                                           "weak_gains"],
    "parent": {"metric": 0.964517, "train_error": 0.020134, "new_error": 0.142857, "old_error": 0.021053},
    "confusion": {"pair": ["label_a", "label_b"]},
    "new_rows": {"rows": 14, "confusion": {"pair": ["label_a", "label_b"]}},
    "recent": [{"round": r, "stage": s, "tools": ["plain", "new_weight", "replay_mix"], "selected": "parent",
                "best_gain": 0.0} for r, s in ((5, 3), (6, 4), (7, 5))]}
TRIED = ["1:plain,class_balance,new_weight:0.0067", "3:plain,recency,confusion_pair:0.5128", "5:plain,class_balance:0.0",
         "6:plain,new_weight,new_weight:-0.0", "7:plain,new_weight,new_weight,replay_mix,new_confusion_focal:0.0"]


def test_code_prompt_fits_its_limit_in_both_configurations():
    limit = int(B.thresholds()["code_prompt_chars"])
    for disabled in ([], PRODUCTION):
        messages = code_messages(ROUND8_REPORT, TRIED, limit, disabled)
        assert sum(len(m["content"]) for m in messages) <= limit
        assert json.loads(messages[1]["content"])["api"] == code_api(disabled)


def test_code_prompt_trims_the_oldest_attempts_first():
    """A prompt over its limit loses earlier attempts first: the model keeps seeing the tools it tried last."""
    limit = int(B.thresholds()["code_prompt_chars"])
    kept = json.loads(code_messages(ROUND8_REPORT, TRIED, limit)[1]["content"])["tried"]   # full api: some must go
    assert 0 < len(kept) < len(TRIED) and kept == TRIED[-len(kept):]


def test_disabled_structure_is_rejected_before_training(a_rows):
    parent, rows = a_rows
    column = int(np.argmin([len(np.unique(c)) for c in rows.x.T]))     # fewest levels, found from the data
    plans = {"widen": {"widen": 2}, "branch": {"branch": BranchSpec(hidden=2)},
             "derived_branch": {"branch": BranchSpec(hidden=2, derived=["arcsinh"])},
             "regime_branch": {"branch": BranchSpec(hidden=2, regime_columns=[column])}}
    # Each plan stays allowed while only the other structural tools are disabled (any branch needs 'branch').
    others = {"widen": ["branch", "derived_branch", "regime_branch"], "branch": ["derived_branch", "regime_branch", "widen"],
              "derived_branch": ["regime_branch", "widen"], "regime_branch": ["derived_branch", "widen"]}
    for tool, fields in plans.items():
        plan = TrainPlan(tool="t", params={}, epochs=1, **fields)
        assert plan_problem(plan, []) is None and plan_problem(plan, others[tool]) is None
        assert f"tool '{tool}' is disabled" in plan_problem(plan, [tool])
        assert plan_problem(plan, PRODUCTION)
    with pytest.raises(ValueError, match="tool 'widen' is disabled"):
        tool_api(PRODUCTION).train(parent, rows, TrainPlan(tool="t", params={}, epochs=1, widen=2))
    with pytest.raises(ValueError, match="plan must be api.TrainPlan"):
        tool_api([]).train(parent, rows, {"epochs": 1})
    wide = tool_api([]).train(parent, rows, TrainPlan(tool="t", params={}, epochs=1, widen=2))   # K1/K8: allowed
    assert wide.state.meta["hidden"] == parent.meta["hidden"] + 2


def test_output_check_flags_structure_of_disabled_tools(a_rows):
    from rsi.core.weights import add_branch, widen
    parent, rows = a_rows
    column = int(np.argmin([len(np.unique(c)) for c in rows.x.T]))
    wide, plain_branch = widen(parent, 2, 0), add_branch(parent, BranchSpec(hidden=2), rows)
    derived = add_branch(parent, BranchSpec(hidden=2, derived=["arcsinh"]), rows)
    regime = add_branch(parent, BranchSpec(hidden=2, regime_columns=[column]), rows)
    for state in (wide, plain_branch, derived, regime):
        assert structure_problems(state, parent, []) == []
    assert "although tool 'widen' is disabled" in structure_problems(wide, parent, ["widen"])[0]
    assert "although tool 'branch' is disabled" in structure_problems(plain_branch, parent, ["branch"])[0]
    assert structure_problems(plain_branch, parent, ["derived_branch", "regime_branch"]) == []
    assert "although tool 'derived_branch' is disabled" in structure_problems(derived, parent, ["derived_branch"])[0]
    assert "although tool 'regime_branch' is disabled" in structure_problems(regime, parent, ["regime_branch"])[0]
    assert structure_problems(derived, derived, PRODUCTION) == []      # continuing a branch the parent has adds nothing


@pytest.fixture(scope="module")
def b_small(tmp_path_factory):
    pack = ROOT / "data" / "raw" / "official_1_0_4" / "B"
    folder = tmp_path_factory.mktemp("b_parent")
    shutil.copyfile(pack / "checkpoint.npz", folder / "checkpoint.npz")
    parent = load_model(folder)
    rows = load_rows(pack / "public" / "train.jsonl", task_info({"task": "regression", "metric": "rmse"}, parent.meta),
                     "train")
    return folder, B.subset(rows, np.arange(len(rows.y)) % 40 == 0)


WIDEN = ("def train_tool(parent, train, api):\n"
         "    plan = api.TrainPlan(tool='wide', params={}, epochs=1, widen=2)\n"
         "    return api.train(parent, train, plan)\n")
BYPASS = ("import rsi.core\n"
          "def train_tool(parent, train, api):\n"
          "    plan = api.TrainPlan(tool='wide', params={}, epochs=1, widen=2)\n"
          "    return rsi.core.train(parent, train, plan)\n")


def test_disabled_tools_reach_the_child_and_its_output_check(b_small, tmp_path):
    folder, rows = b_small
    limits = ToolLimits(timeout_s=120)
    stopped = run_tool(WIDEN, "wide", folder, rows, tmp_path, limits, disabled=PRODUCTION)
    assert stopped.stage == "run" and "tool 'widen' is disabled" in stopped.problems[0]
    bypass = run_tool(BYPASS, "bypass", folder, rows, tmp_path, limits, disabled=PRODUCTION)
    assert bypass.stage == "checks" and any("although tool 'widen' is disabled" in p for p in bypass.problems)
    allowed = run_tool(WIDEN, "wide", folder, rows, tmp_path, limits)      # disabled_tools empty (K1, K8)
    assert allowed.ok, allowed.problems


def test_mock_tool_passes_the_production_checks(a_rows):
    parent, rows = a_rows
    for step in ("code", "repair"):
        code = parse_code(mock_reply([{"role": "user", "content": json.dumps({"step": step})}]))["code"]
        scope = {}
        exec(compile(code, "mock_tool.py", "exec"), scope)
        assert scope["train_tool"](parent, rows, tool_api(PRODUCTION)).steps_added > 0
