"""rsi-4 wave 3: core switches wired from thresholds, the mild-tier old-row floor, the adaptive new-row share,
the unified regime rule and the ablation switches. Every key's default reproduces the behaviour without it."""
import json
from pathlib import Path

import numpy as np
import pytest

from rsi.core.types import TrainPlan
from rsi.harness import submission
from rsi.strategy import backend as B
from rsi.strategy.decide import decide
from rsi.strategy.llm import MockModel, default_experiment
from rsi.strategy.notebook import Notebook
from rsi.strategy.race import adaptive_share, new_focus_plans, plan_switches, race
from rsi.tools import ToolContext, describe, registry
from strategy_fakes import CLS, REG, FakeCore, dataset, entry, state

ROOT = Path(__file__).resolve().parents[3]
CALIBRATION = ROOT / "configs" / "rsi" / "calibration"
OFFICIAL = ROOT / "data" / "raw" / "official_1_0_4"
K9 = json.loads((CALIBRATION / "K9.json").read_text(encoding="utf-8"))
K8 = json.loads((CALIBRATION / "K8.json").read_text(encoding="utf-8"))
TH9 = dict(K8, **K9)  # rsi-3 base (K8) with one submission, independent of the production file
NEW_KEYS = ("own_adam_steps", "interpolate_select", "regime_rule", "mild_old_floor", "notebook", "disabled_tools",
            "strategy_layer")


def focus_ctx(n=200, n_new=8, report=None):
    rng = np.random.default_rng(0)
    new = np.zeros(n, bool)
    new[-n_new:] = True
    train = dataset(rng.normal(size=(n, 2)), rng.normal(size=n), new=new, group=new.astype(int))
    vnew = np.zeros(40, bool)
    vnew[-6:] = True
    val = dataset(rng.normal(size=(40, 2)), rng.normal(size=40), role="validation", new=vnew, group=vnew.astype(int))
    return ToolContext(parent=state(), train=train, val=val, task=REG, report=report or {}, budget_s=60.0)


# ------------------------------------------------------------------ defaults

def test_new_keys_in_production_and_complete_configs_but_not_in_k9_or_defaults():
    production = json.loads((ROOT / "configs" / "rsi" / "thresholds.json").read_text(encoding="utf-8"))
    for key in NEW_KEYS:
        assert key in production and key not in K9 and key not in B.DEFAULT_THRESHOLDS
        for name in ("K1", "K8", "K11"):
            assert key in json.loads((CALIBRATION / f"{name}.json").read_text(encoding="utf-8"))
    assert production["own_adam_steps"] is True and production["disabled_tools"]
    assert all("share" not in v and "lr_schedule" not in v for v in K9["new_focus_variants"])


def test_k9_focus_plans_keep_default_switches():
    plans, notes = new_focus_plans(registry(), focus_ctx(), [], TH9)
    assert [label for label, _ in plans] == ["gentle", "strong"]
    for _, plan in plans:
        assert (plan.own_adam_steps, plan.lr_schedule, plan.lr_floor, plan.weight_average) == (False, "constant", 0.05, "none")
        assert plan.params["new_weight"] == 10.0 and "adaptive_share" not in plan.params and plan_switches(plan) == {}
    assert all("switches" not in n and "adaptive_share" not in n for n in notes)


# ------------------------------------------------------------------ W1 wiring

def test_variant_switches_reach_the_plan():
    variants = [dict(K9["new_focus_variants"][0], lr_schedule="cosine", lr_floor=0.1, weight_average="tail"),
                K9["new_focus_variants"][1]]
    plans, notes = new_focus_plans(registry(), focus_ctx(), [], dict(TH9, new_focus_variants=variants))
    gentle, strong = plans[0][1], plans[1][1]
    assert (gentle.lr_schedule, gentle.lr_floor, gentle.weight_average) == ("cosine", 0.1, "tail")
    assert (strong.lr_schedule, strong.weight_average) == ("constant", "none")
    assert notes[0]["switches"] == {"lr_schedule": "cosine", "lr_floor": 0.1, "weight_average": "tail"}
    assert plan_switches(gentle) == {"lr_schedule": "cosine", "lr_floor": 0.1, "weight_average": "tail"}
    # A model experiment with the same tool settings replaces an unswitched variant only.
    same = [{"tool": "new_weight", "params": {"new_weight": 10, "epochs": e, "lr_scale": s}} for e, s in ((2, 0.1), (5, 1.0))]
    plans, notes = new_focus_plans(registry(), focus_ctx(), same, dict(TH9, new_focus_variants=variants))
    assert [label for label, _ in plans] == ["gentle"] and "equivalent" in notes[1]["why"]


def test_own_adam_steps_applies_to_every_raced_plan():
    core = FakeCore()
    seen = []
    real = core.train

    def train(parent, data, plan, **kw):
        seen.append((plan.tool, plan.own_adam_steps))
        return real(parent, data, plan, **kw)
    core.train = train
    ctx = focus_ctx(n_new=40)
    focus = [("gentle", TrainPlan(tool="new_weight", params={}))]
    plans = [TrainPlan(tool="plain", params={}), focus[0][1], TrainPlan(tool="l2sp", params={})]
    B.use(core=core)
    try:
        for flag in (False, True):
            seen.clear()
            th = dict(TH9, **({"own_adam_steps": True} if flag else {}))
            results = race(state(), ctx.train, ctx.val, REG, plans, 60.0, thresholds=th, focus=focus, holdout=True)
            assert seen and all(own is flag for _, own in seen)  # holdout retrains included
            assert next(r for r in results if r["name"] == "new_weight[gentle]")["source"] == "new_focus"
            assert all(r["plan"].own_adam_steps is flag for r in results if r["kind"] == "train")
    finally:
        B.use()
    assert all(p.own_adam_steps is False for p in plans)  # the given plans are not modified


def bare_run(th, tmp=None):
    run = submission.RoundRun.__new__(submission.RoundRun)
    run.B, run.th, run.anomalies = B, dict(th), []
    from rsi.strategy.toolbook import ToolBook
    run.toolbook = ToolBook()
    return run


def test_interpolate_select_sets_the_tool_default():
    tools, note = bare_run(TH9).round_tools()
    assert tools["interpolate"].plans(focus_ctx())[0].post == [{"op": "interpolate", "alphas": [0.25, 0.5, 0.75, 1.0]}]
    assert note["interpolate_select"] == "validation" and note["own_adam_steps"] is False
    tools, note = bare_run(dict(TH9, interpolate_select="holdout")).round_tools()
    plan = tools["interpolate"].plans(focus_ctx())[0]
    assert plan.post[0]["select"] == "holdout" and plan_switches(plan) == {"interpolate_select": "holdout"}
    assert "select[validation|holdout]=holdout" in describe([tools["interpolate"]], 2000)
    # An explicit model choice still wins, and the class default is untouched.
    assert "select" not in tools["interpolate"].plans(focus_ctx(), select="validation")[0].post[0]
    assert registry()["interpolate"].params["select"]["default"] == "validation"


# ------------------------------------------------------------------ W3 adaptive share

@pytest.mark.parametrize("p,s,w", [(0.04, 0.2, 6.0), (0.09, 0.3, 0.3 * 0.91 / (0.09 * 0.7)),
                                   (0.001, 0.15, 30.0), (0.3, 0.5, 0.5 * 0.7 / (0.3 * 0.5)), (0.6, 0.5, 1.0)])
def test_adaptive_share_formula_and_clamp(p, s, w):
    out = adaptive_share(p)
    assert out["s"] == pytest.approx(s) and out["w"] == pytest.approx(w, rel=1e-5)
    assert 1.0 <= out["w"] <= 30.0
    assert adaptive_share(0.04, 0.3, 0.4)["s"] == pytest.approx(0.3)


def test_adaptive_share_variant_records_p_s_w():
    variants = [dict(K9["new_focus_variants"][0], share="sqrt"), K9["new_focus_variants"][1]]
    ctx = focus_ctx(n=200, n_new=8)  # p = 0.04
    plans, notes = new_focus_plans(registry(), ctx, [], dict(TH9, new_focus_variants=variants))
    gentle = plans[0][1]
    assert gentle.params["new_weight"] == pytest.approx(6.0) and gentle.params["adaptive_share"]["p"] == 0.04
    assert notes[0]["adaptive_share"]["s"] == pytest.approx(0.2) and notes[0]["params"]["new_weight"] == pytest.approx(6.0)
    w = np.asarray(gentle.sample_weight)
    assert w[ctx.train.new].mean() / w[~ctx.train.new].mean() == pytest.approx(6.0)
    assert w[ctx.train.new].sum() / w.sum() == pytest.approx(0.2)  # the target weight share
    assert plans[1][1].params["new_weight"] == 10.0 and "adaptive_share" not in plans[1][1].params


# ------------------------------------------------------------------ W2 old-row floor

def cls_entry(name, kind="train", *, new, old, n_old=100):
    e = entry(name, kind, new=new, old=old, task=CLS)
    e["error"] = {k: 1.0 - v["metric"] for k, v in e["metrics"].items()}
    e["metrics"]["old"]["n"] = n_old
    return e


MILD = {"tier": "mild", "evidence": "strong", "flags": [], "drift_ratio": 1.0, "rows": {"new_validation": 40}}


def test_mild_old_floor_classification():
    parent = cls_entry("parent", "parent", new=0.80, old=0.98)  # old error 0.02 on 100 rows: 5 % allows 0.001
    plain = cls_entry("plain", new=0.85, old=0.97)              # old error 0.03: one more wrong row
    worse = cls_entry("l2sp", new=0.86, old=0.95)               # three more wrong rows
    base = decide([parent, plain, worse], MILD, CLS, dict(TH9, mild_rank="all"))
    assert set(base["blocked"]) == {"plain", "l2sp"} and "old_allowance" not in base
    same = decide([parent, plain, worse], MILD, CLS, dict(TH9, mild_rank="all", mild_old_floor=0))
    assert same["blocked"] == base["blocked"] and same["eligible"] == base["eligible"]
    floor = decide([parent, plain, worse], MILD, CLS, dict(TH9, mild_rank="all", mild_old_floor=2))
    assert "plain" in floor["eligible"] and "l2sp" in floor["blocked"]  # 0.03 - 0.02 <= 2/100 < 0.05 - 0.02
    assert floor["old_allowance"]["plain"] == {"relative_abs": 0.001, "floor_abs": 0.02, "old_rows": 100, "used": "floor"}
    assert "floor 2/100 old rows" in floor["blocked"]["l2sp"]
    row = next(r for r in floor["table"] if r["name"] == "plain")
    assert row["old_allowed_abs"] == pytest.approx(0.02) and row["old_allowed"] == pytest.approx(0.05)


def test_mild_old_floor_leaves_regression_unchanged():
    parent = entry("parent", "parent", new=10.0, old=10.0)
    cand = entry("plain", new=9.0, old=10.6)
    for floor in (0, 2, 50):
        d = decide([parent, cand], MILD, REG, dict(TH9, mild_rank="all", mild_old_floor=floor))
        assert "plain" in d["blocked"] and "old_allowance" not in d


# ------------------------------------------------------------------ W4 unified regime rule

def public_rows(key):
    from rsi.core.data import Flattener
    path = OFFICIAL / key / "public" / "train.jsonl"
    if not path.is_file():
        pytest.skip("official public data not present")
    flat, rows = Flattener(), []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(flat(json.loads(line)["inputs"])[1])
    return np.asarray(rows, dtype=np.float64)


C_COLUMNS = [0, 1, 4, 5, 6, 7, 11, 12, 17, 18, 19, 20, 21, 22, 23]


@pytest.mark.parametrize("key,columns,regimes", [("A", [], 0), ("B", [], 0), ("C", C_COLUMNS, 6)])
def test_unified_rule_on_official_public_rows(key, columns, regimes):
    from rsi.core.weights import fit_regime_cells, unified_regimes
    from rsi.strategy.diagnose import regime_scan
    from rsi.tools import analyzers as az
    x = public_rows(key)
    found = unified_regimes(x)
    assert found["columns"] == columns and found["n_regimes"] == regimes
    scan = regime_scan(x, rule="unified")
    tool = az.regime_columns(x, rule="unified")
    assert scan["columns"] == columns and [c["column"] for c in tool] == columns  # one rule for both
    if key == "C":
        assert {21, 22, 23} <= set(columns) and 15 not in columns
        assert scan["n_regimes"] == 6 and sorted(found["shares"], reverse=True)[0] == pytest.approx(0.388, abs=0.002)
        assert len(fit_regime_cells(x, columns, 0)["regime_centers"]) == 6
        # Legacy (default) results stay as they were.
        assert [c["column"] for c in az.regime_columns(x)] == [4, 15, 17, 23]
        assert len(regime_scan(x)["columns"]) == 17


def test_regime_branch_uses_joint_cells_under_unified_rule():
    from rsi.tools.library import RegimeBranch
    rng = np.random.default_rng(1)
    n = 600
    cond = rng.integers(0, 3, n)  # three operating conditions moving two columns together, one free column
    x = np.c_[np.array([0.0, 10.0, 25.0])[cond] + rng.normal(0, 0.01, n),
              np.array([1.0, 2.0, 3.0])[cond] + rng.normal(0, 0.001, n), rng.normal(size=n)]
    train = dataset(x, rng.normal(size=n))
    parent = state(d=3)
    parent.meta.update(paths=["a", "b", "c"], task="regression", classes=[], hidden=2)
    ctx = ToolContext(parent=parent, train=train, val=train, task=REG, report={"regime_rule": "unified"}, budget_s=9)
    plan = RegimeBranch().plans(ctx)[0]
    assert plan.branch.regime_cells is True and plan.branch.regime_columns == [0, 1]
    assert plan.params["regime_rule"] == "unified" and plan.params["regime_count"] == 3
    legacy = RegimeBranch().plans(ToolContext(parent=parent, train=train, val=train, task=REG, report={}, budget_s=9))[0]
    assert legacy.branch.regime_cells is False and "regime_rule" not in legacy.params
    from rsi.core.weights import fit_regime_cells
    assert len(fit_regime_cells(x, [0, 1], 0)["regime_centers"]) == 3


def test_checkup_reads_regime_rule():
    from rsi.strategy.diagnose import diagnose
    rng = np.random.default_rng(2)
    n = 300
    cond = rng.integers(0, 2, n)
    x = np.c_[cond * 5.0 + rng.normal(0, 0.01, n), cond * 2.0 + rng.normal(0, 0.001, n)]
    train = dataset(x, rng.normal(size=n))
    val = dataset(x[:30], rng.normal(size=30), role="validation")
    B.use(core=FakeCore())
    try:
        legacy = diagnose(state(), train, val, REG, [], Notebook(), thresholds=TH9)
        unified = diagnose(state(), train, val, REG, [], Notebook(), thresholds=dict(TH9, regime_rule="unified"))
    finally:
        B.use()
    assert legacy["regime_rule"] == "legacy" and "rule" not in legacy["regimes"]
    assert unified["regimes"]["columns"] == [0, 1] and unified["regimes"]["n_regimes"] == 2
    assert unified["regime_rule"] == "unified" and "regime_columns" in unified["flags"]


# ------------------------------------------------------------------ W5 ablation switches (unit level)

def test_disabled_tools_leave_menu_fallback_and_rule_candidates():
    off = ["new_weight", "branch", "plain"]
    tools, note = bare_run(dict(TH9, disabled_tools=off)).round_tools()
    assert "new_weight" not in tools and "branch" not in tools and "plain" in tools
    assert note["disabled_tools"] == ["new_weight", "branch"] and "plain_kept" in note
    plans, notes = new_focus_plans(tools, focus_ctx(), [], TH9)
    assert plans == [] and all(n["why"] == "tool not in the library" for n in notes)
    assert default_experiment({"flags": ["low_new_share"]}, tools)[0]["tool"] != "new_weight"
    from rsi.strategy.llm import validate_plan
    plan, problems = validate_plan({"hypothesis": "h", "experiments": [{"tool": "new_weight"}]}, tools, None)
    assert plan is None and "unknown tool new_weight" in problems
    full, _ = bare_run(TH9).round_tools()
    assert set(full) - set(tools) == {"new_weight", "branch"}


def test_new_focus_false_removes_rule_candidates():
    plans, notes = new_focus_plans(registry(), focus_ctx(), [], dict(TH9, new_focus=False))
    assert plans == [] and notes == [{"added": False, "why": "new_focus off"}]


def test_max_new_tools_zero_writes_no_tool():
    run = bare_run(dict(TH9, max_new_tools=0))
    run.rnd = None  # write_tool would need the model: never reached
    assert run.write_new_tool({"new_tool_trigger": True}, {}) is None
    assert run.anomalies == ["new tool triggered but model-written tools are off (max_new_tools 0)"]
    assert not run.toolbook.can_write(0)  # nothing is adopted, so no library tool appears either
    off = bare_run(dict(TH9, strategy_layer=False))
    assert off.write_new_tool({"new_tool_trigger": True}, {}) is None and "strategy layer is off" in off.anomalies[0]


# ------------------------------------------------------------------ W5 / W6 harness rounds

PACK = OFFICIAL / "B"


@pytest.fixture()
def work(tmp_path, monkeypatch):
    if not PACK.is_dir():
        pytest.skip("official B package not present")
    monkeypatch.setenv("RSI_WORKSPACE", str(tmp_path / "workspace"))
    return tmp_path


def staged_round(tmp, monkeypatch, th, notes=True, model=None):
    """One experiment round on a new stage (last 40 train / 5 validation rows new) under thresholds th."""
    from test_strategy_harness import FakeRound
    from test_strategy_rsi4 import stage_state
    monkeypatch.setattr(B, "thresholds", lambda path=None: dict(th))
    rnd = FakeRound(tmp, model or MockModel(), round_index=4)
    folder = stage_state(tmp, rnd)
    if notes:
        book = Notebook()
        book.add("low_new_share; mild drift", "zebra_action", "measured rmse gain +3%", gain=0.03, round_index=2,
                 stage=0, flags=["low_new_share"])
        book.caution(3, [("quokka_tool", "blocked old-row error")])
        book.save(folder)
        rounds = [{"round": i, "stage": 0, "kind": "experiment", "tools": ["plain", "walrus_tool"], "selected": "plain",
                   "best_gain": 0.01} for i in (2, 3)]
        (folder / "rsi" / "log.json").write_text(json.dumps({"version": 1, "rounds": rounds}), encoding="utf-8")
    rnd.state_path = str(folder)
    submission.train(rnd)
    return rnd


def prompts(rnd):
    return [r["messages"][-1]["content"] for r in rnd.model_fn.requests]


def test_notebook_off_hides_notes_cautions_and_history(work, monkeypatch):
    on = staged_round(work / "on", monkeypatch, TH9)
    text = " ".join(prompts(on))
    assert "zebra_action" in text and "quokka_tool" in text and "walrus_tool" in text
    off = staged_round(work / "off", monkeypatch, dict(TH9, notebook=False))
    config = off.record["configuration"]
    assert [c["step"] for c in config["calls"]] == ["plan", "choose"] or config["calls"][0]["step"] == "plan"
    for content in prompts(off):
        assert "zebra_action" not in content and "quokka_tool" not in content and "walrus_tool" not in content
        assert '"recent"' not in content
    assert config["plan_notes"][0]["notebook"] is False
    saved = json.loads((Path(off.saved[-1]) / "rsi" / "notebook.json").read_text(encoding="utf-8"))
    assert len(saved["entries"]) == 2  # this round's note is still recorded


def test_strategy_layer_off_races_only_plain_and_rule_candidates(work, monkeypatch):
    rnd = staged_round(work, monkeypatch, dict(TH9, strategy_layer=False), notes=False,
                       model=MockModel(plan_tool="l2sp"))
    config = rnd.record["configuration"]
    trained = [r["name"] for r in config["results"] if r["kind"] == "train"]
    assert trained == ["plain", "new_weight[gentle]", "new_weight[strong]"]
    assert config["experiments"] == [{"tool": "l2sp", "params": {}}]  # recorded, not trained
    assert {"status": "strategy layer off", "not_trained": ["l2sp"]} in config["plan_notes"]
    assert [c["step"] for c in config["calls"]][0] == "plan" and rnd.record["model_call_ids"]
    if config["decision"]["eligible"]:
        assert any(c["step"] == "choose" for c in config["calls"])


def test_k10_round_records_switches_in_notes_and_training_json(work, monkeypatch):
    k10 = json.loads((CALIBRATION / "K10.json").read_text(encoding="utf-8"))
    th = dict(TH9, **dict(k10, max_submit=3))
    rnd = staged_round(work, monkeypatch, th, notes=False, model=MockModel(plan_tool="interpolate"))
    config = rnd.record["configuration"]
    note = config["plan_notes"][0]
    assert note["status"] == "switches" and note["own_adam_steps"] is True
    assert note["interpolate_select"] == "holdout" and note["regime_rule"] == "unified"
    gentle = next(n for n in config["plan_notes"] if n.get("label") == "gentle")
    assert gentle["adaptive_share"]["p"] == pytest.approx(40 / 352, abs=0.01) and "w" in gentle["adaptive_share"]
    results = {r["name"]: r for r in config["results"]}
    assert results["new_weight[gentle]"]["switches"] == {"own_adam_steps": True, "lr_schedule": "cosine",
                                                         "weight_average": "tail"}
    assert results["interpolate"]["switches"] == {"own_adam_steps": True, "interpolate_select": "holdout"}
    assert config["thresholds"]["values"]["mild_old_floor"] == 2
    assert rnd.submitted
    for item in rnd.submitted:
        record = json.loads((Path(item["dir"]) / "training.json").read_text(encoding="utf-8"))["rsi"]["plan"]
        assert record["own_adam_steps"] is True and item["configuration"]["switches"]["own_adam_steps"] is True
        if record["tool"] == "new_weight" and record["params"].get("adaptive_share"):
            assert record["lr_schedule"] == "cosine" and record["weight_average"] == "tail"
            assert record["adaptive_share"]["w"] == pytest.approx(record["params"]["new_weight"])
        if record["tool"] == "interpolate":
            assert record["interpolate_select"] == "holdout"


@pytest.mark.parametrize("name,extra", [("K10a", {"own_adam_steps": True, "interpolate_select": "holdout",
                                                  "regime_rule": "unified"}),
                                        ("K10c", {"mild_old_floor": 2, "mild_rank": "medium"}),
                                        ("A1", None), ("A2", None), ("A3", None), ("A4", None), ("A5", None)])
def test_calibration_configs(name, extra):
    k10 = json.loads((CALIBRATION / "K10.json").read_text(encoding="utf-8"))
    cfg = json.loads((CALIBRATION / f"{name}.json").read_text(encoding="utf-8"))
    ablations = {"A1": {"strategy_layer": False}, "A2": {"notebook": False},
                 "A3": {"disabled_tools": ["branch", "derived_branch", "regime_branch", "widen"]},
                 "A4": {"max_new_tools": 0}, "A5": {"new_focus": False}}
    if name in ablations:
        assert cfg == dict(k10, **ablations[name])
    else:
        assert cfg == dict(K9, **extra)
    k10b = json.loads((CALIBRATION / "K10b.json").read_text(encoding="utf-8"))
    gentle, strong = k10b["new_focus_variants"]
    assert gentle == dict(K9["new_focus_variants"][0], share="sqrt", lr_schedule="cosine", weight_average="tail")
    assert strong == K9["new_focus_variants"][1] and dict(k10b, new_focus_variants=K9["new_focus_variants"]) == K9
    a = json.loads((CALIBRATION / "K10a.json").read_text(encoding="utf-8"))
    c = json.loads((CALIBRATION / "K10c.json").read_text(encoding="utf-8"))
    assert k10 == {**a, **c, "new_focus_variants": k10b["new_focus_variants"]}
