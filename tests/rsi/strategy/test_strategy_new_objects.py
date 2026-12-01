"""Decision rules and the rule-added candidate for newly arrived objects (scored rows come from them):
ranking basis by evidence, jump-tier new/old tradeoff, tool margin over plain, new-focus candidate."""
import numpy as np
import pytest

from rsi.harness import submission
from rsi.strategy import backend as B
from rsi.strategy.decide import choose, decide
from rsi.strategy.llm import MockModel
from rsi.strategy.race import new_focus_plan, new_focus_plans, race, summary
from rsi.tools import analyzers as az
from rsi.tools import registry
from rsi.tools.base import ToolContext
from strategy_fakes import REG, FakeCore, FakeTool, dataset, entry, state

TH = dict(B.DEFAULT_THRESHOLDS, mild_old_tolerance=0.05, weak_shrink=False)  # code defaults + K1, independent of the production file


def rep(tier="mild", evidence="strong", rows=264):
    return {"tier": tier, "evidence": evidence, "flags": [], "rows": {"new_validation": rows}}


# ------------------------------------------------------------------ ranking basis by evidence

def c_like():
    # New rows are 1 % of the validation rows: new-row error -10 %, old-row error +2 %, all rows slightly worse.
    parent = entry("parent", "parent", new=100.0, old=10.0, all_=0.01 * 100 + 0.99 * 10)
    plain = entry("plain", new=100.0, old=10.0, all_=0.01 * 100 + 0.99 * 10)
    tool = entry("new_weight", new=90.0, old=10.2, all_=0.01 * 90 + 0.99 * 10.2)
    return [parent, plain, tool]


def test_mild_strong_evidence_ranks_by_new_rows_only_when_switched_on():
    d = decide(c_like(), rep(), REG, dict(TH, mild_rank="all"))
    assert d["tier"] == "mild" and d["gated"]["new_weight"] == "not better than the parent" and d["top"] is None
    d = decide(c_like(), rep(), REG, dict(TH, mild_rank="strong"))
    assert d["top"] == "new_weight" and d["rank_basis"].startswith("new-row")
    assert d["rank_reason"] == "strong evidence (264 new validation rows)"


def test_mild_rank_strong_and_medium_follow_the_evidence():
    medium = rep(evidence="medium", rows=14)
    d = decide(c_like(), medium, REG, dict(TH, mild_rank="strong"))
    assert d["rank_basis"].startswith("all-row") and d["top"] is None
    d = decide(c_like(), medium, REG, dict(TH, mild_rank="medium"))
    assert d["rank_basis"].startswith("new-row") and d["top"] == "new_weight"
    d = decide(c_like(), rep(evidence="weak", rows=4), REG, dict(TH, mild_rank="medium"))
    assert d["rank_basis"].startswith("all-row")


# ------------------------------------------------------------------ jump tier tradeoff

def jump_case():
    parent = entry("parent", "parent", new=100.0, old=10.0)
    plain = entry("plain", new=100.0, old=10.0)
    good = entry("branch", new=87.0, old=10.1)     # new-row gain 13 %, old +1 %
    costly = entry("widen", new=90.0, old=14.0)    # new-row gain 10 %, old +40 %
    return [parent, plain, good, costly]


def test_jump_tradeoff_versus_flat_gain():
    d = decide(jump_case(), rep("jump"), REG, dict(TH, jump_rule="gain"))
    assert "below 20%" in d["gated"]["branch"] and d["top"] is None
    d = decide(jump_case(), rep("jump"), REG, dict(TH, jump_rule="tradeoff"))
    assert d["top"] == "branch" and "branch" in d["eligible"]
    assert "widen" in d["blocked"] and "jump tier, rule tradeoff" in d["blocked"]["widen"]
    rows = {r["name"]: r for r in d["table"]}
    assert rows["branch"]["old_allowed"] == pytest.approx(0.13) and rows["widen"]["old_allowed"] == pytest.approx(0.10)


def test_jump_tradeoff_keeps_old_cap():
    parent = entry("parent", "parent", new=100.0, old=10.0)
    huge = entry("branch", new=10.0, old=25.0)     # gain 90 % would allow +90 %, cap 2x still blocks
    d = decide([parent, entry("plain", new=100.0, old=10.0), huge], rep("jump"), REG,
               dict(TH, jump_rule="tradeoff", jump_tradeoff_k=2.0))
    assert "2x" in d["blocked"]["branch"]


# ------------------------------------------------------------------ tool margin over plain

def margin_case(tool_all):
    parent = entry("parent", "parent", new=11.0, old=11.0, all_=11.0)
    plain = entry("plain", new=10.0, old=10.0, all_=10.0)
    tool = entry("widen", new=10.0, old=10.0, all_=tool_all)
    return [parent, plain, tool]


def test_tool_margin_orders_plain_first_for_tiny_wins():
    tiny = 10.0 * (1 - 0.000003)
    d = decide(margin_case(tiny), rep(), REG, dict(TH, tool_margin=0.005))
    assert d["eligible"] == ["plain", "widen"]
    assert {r["name"]: r for r in d["table"]}["widen"]["within_tool_margin"] is True
    d = decide(margin_case(9.8), rep(), REG, dict(TH, tool_margin=0.005))
    assert d["eligible"] == ["widen", "plain"] and "within_tool_margin" not in d["table"][1]
    d = decide(margin_case(tiny), rep(), REG, dict(TH, tool_margin=0.0))
    assert d["eligible"] == ["widen", "plain"]


# ------------------------------------------------------------------ new-focus candidate

def focus_data(new_train=3, n_train=40, new_val=2):
    tr = dataset(np.zeros((n_train, 2)), np.zeros(n_train), new=np.r_[np.zeros(n_train - new_train, bool),
                                                                       np.ones(new_train, bool)])
    va = dataset(np.zeros((6, 2)), np.zeros(6), role="validation", new=np.r_[np.zeros(6 - new_val), np.ones(new_val)])
    return tr, va


def ctx_for(tr, va):
    return ToolContext(parent=state(), train=tr, val=va, task=REG, report={"flags": []}, budget_s=60.0)


ON = dict(TH, new_focus=True, new_focus_tool="replay_mix", new_focus_param=0.3, new_focus_max_share=0.15)


def test_new_focus_added_with_the_tool_weights():
    tr, va = focus_data()
    plan, info = new_focus_plan(registry(), ctx_for(tr, va), [{"tool": "widen", "params": {}}], ON)
    assert info["added"] and plan.tool == "replay_mix" and plan.params["new_fraction"] == pytest.approx(0.3)
    assert np.allclose(plan.sample_weight, az.replay_mix_weights(tr.new, 0.3))
    plan, _ = new_focus_plan(registry(), ctx_for(tr, va), [], dict(ON, new_focus_tool="new_weight", new_focus_param=10))
    assert plan.tool == "new_weight" and np.allclose(plan.sample_weight, az.new_weights(tr.new, 10.0))


@pytest.mark.parametrize("change", ["replay_mix", "new_weight", "no_new", "share", "off", "no_val"])
def test_new_focus_not_added(change):
    tr, va = focus_data(new_train=0 if change == "no_new" else 10 if change == "share" else 3,
                        new_val=0 if change == "no_val" else 2)
    experiments = [{"tool": change, "params": {}}] if change in ("replay_mix", "new_weight") else []
    th = dict(ON, new_focus=change != "off")
    plan, info = new_focus_plan(registry(), ctx_for(tr, va), experiments, th)
    assert plan is None and not info["added"]


def test_new_focus_trained_right_after_plain_and_never_skipped():
    tr, va = focus_data()
    run = object.__new__(submission.RoundRun)
    run.th, run.isolated, run.focus = ON, [], None
    tools = {**registry(), "widen": FakeTool("widen")}
    plans, notes = run.build_plans({"experiments": [{"tool": "widen", "params": {}}]}, tools, ctx_for(tr, va))
    assert [p.tool for p in plans] == ["plain", "replay_mix", "widen"] and plans[1] is run.focus[0][1]
    assert notes[0]["status"] == "added by rule" and notes[0]["source"] == "new_focus"
    fake = FakeCore()
    B.use(core=fake)
    try:
        clock = iter(range(0, 1000, 50))
        out = race(state(), tr, va, REG, [plans[2], plans[1], plans[0]], budget_s=60, holdout=False,
                   thresholds=ON, clock=lambda: next(clock), focus=run.focus)
    finally:
        B.use()
    assert [r["name"] for r in out] == ["parent", "plain", "replay_mix", "widen"]
    assert out[2]["source"] == "new_focus" and out[2]["ok"]
    assert out[3]["error_text"] == "skipped: compute budget"


# ------------------------------------------------------------------ new-focus variants (gentle and strong)

VARIANTS = [{"label": "gentle", "tool": "new_weight", "param": 10, "epochs": 2, "lr_scale": 0.1},
            {"label": "strong", "tool": "new_weight", "param": 10, "epochs": 5, "lr_scale": 1.0}]
VAR = dict(ON, new_focus_tool="new_weight", new_focus_param=10, new_focus_variants=VARIANTS)


def test_variants_added_in_order_and_a_weaker_model_plan_does_not_suppress_them():
    tr, va = focus_data()
    experiments = [{"tool": "new_weight", "params": {"new_weight": 4}}]
    pairs, notes = new_focus_plans(registry(), ctx_for(tr, va), experiments, VAR)
    assert [label for label, _ in pairs] == ["gentle", "strong"]
    (_, gentle), (_, strong) = pairs
    assert (gentle.epochs, strong.epochs) == (2, 5)
    assert gentle.learning_rate == pytest.approx(0.1 * 0.003) and strong.learning_rate is None
    for plan in (gentle, strong):
        assert plan.tool == "new_weight" and np.allclose(plan.sample_weight, az.new_weights(tr.new, 10.0))
    assert [n["label"] for n in notes] == ["gentle", "strong"] and all(n["source"] == "new_focus" for n in notes)


@pytest.mark.parametrize("params,kept", [({"new_weight": 10, "epochs": 2, "lr_scale": 0.1}, ["strong"]),
                                         ({"new_weight": 10}, ["gentle"]),
                                         ({"new_weight": 10, "epochs": 3}, ["gentle", "strong"])])
def test_variant_skipped_only_for_an_equivalent_model_plan(params, kept):
    tr, va = focus_data()
    pairs, notes = new_focus_plans(registry(), ctx_for(tr, va), [{"tool": "new_weight", "params": params}], VAR)
    assert [label for label, _ in pairs] == kept
    skipped = [n for n in notes if not n["added"]]
    assert all("equivalent" in n["why"] for n in skipped) and len(skipped) == 2 - len(kept)


@pytest.mark.parametrize("change", ["no_new", "share", "off", "no_val"])
def test_variants_follow_the_same_trigger(change):
    tr, va = focus_data(new_train=0 if change == "no_new" else 10 if change == "share" else 3,
                        new_val=0 if change == "no_val" else 2)
    pairs, notes = new_focus_plans(registry(), ctx_for(tr, va), [], dict(VAR, new_focus=change != "off"))
    assert pairs == [] and not any(n["added"] for n in notes)


def test_variants_race_after_plain_with_names_and_budget_exemption():
    tr, va = focus_data()
    run = object.__new__(submission.RoundRun)
    run.th, run.isolated, run.focus = VAR, [], []
    tools = {**registry(), "widen": FakeTool("widen")}
    plans, notes = run.build_plans({"experiments": [{"tool": "widen", "params": {}}]}, tools, ctx_for(tr, va))
    assert [p.tool for p in plans] == ["plain", "new_weight", "new_weight", "widen"]
    assert [n.get("label") for n in notes[:2]] == ["gentle", "strong"] and notes[0]["status"] == "added by rule"
    fake = FakeCore()
    B.use(core=fake)
    try:
        clock = iter(range(0, 1000, 50))
        out = race(state(), tr, va, REG, [plans[3], plans[2], plans[1], plans[0]], budget_s=60, holdout=False,
                   thresholds=VAR, clock=lambda: next(clock), focus=run.focus)
    finally:
        B.use()
    assert [r["name"] for r in out] == ["parent", "plain", "new_weight[gentle]", "new_weight[strong]", "widen"]
    assert all(r["ok"] and r["source"] == "new_focus" for r in out[2:4])
    assert [summary(r)["label"] for r in out[2:4]] == ["gentle", "strong"]
    assert out[4]["error_text"] == "skipped: compute budget"


def test_variant_names_survive_the_decision_table_and_the_choice():
    parent = entry("parent", "parent", new=50.0, old=40.0, all_=41.0)
    plain = entry("plain", new=50.5, old=40.5, all_=41.5)
    gentle = entry("new_weight[gentle]", tool="new_weight", new=48.0, old=40.1, all_=41.0)
    strong = entry("new_weight[strong]", tool="new_weight", new=47.0, old=40.3, all_=41.1)
    d = decide([parent, plain, gentle, strong], rep(evidence="strong"), REG, dict(VAR, mild_rank="strong"))
    assert d["eligible"][:2] == ["new_weight[strong]", "new_weight[gentle]"]
    assert {r["name"] for r in d["table"]} >= {"new_weight[gentle]", "new_weight[strong]"}
    names = d["submit"]
    platform = {"parent_artifact_id": "art-parent", "metric": "rmse",
                "submitted": {n: {"artifact_id": f"art-{n}", "summary": {"metrics": {"rmse": 41.0}}} for n in names},
                "local": {n: 41.0 for n in names}, "history": {},  # values agree (a missing one is an anomaly)
                "options": {n: {"tool": "new_weight"} for n in d["eligible"]}}
    model = MockModel(replies=['{"choice": "new_weight[gentle]", "reason": "old rows nearly unchanged"}'])
    out = choose(model, d, platform, calls=[], thresholds=VAR)
    assert out["selected"] == "new_weight[gentle]" and out["artifact_id"] == "art-new_weight[gentle]"
    assert "new_weight[gentle]" in model.requests[0]["messages"][-1]["content"]
