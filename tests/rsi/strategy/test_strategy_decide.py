import json

import numpy as np

from rsi.strategy import backend as B
from rsi.strategy.decide import choose, decide, weak_support
from rsi.strategy.llm import MockModel
from strategy_fakes import CLS, REG, entry, report

import pathlib

CAL = pathlib.Path(B.__file__).resolve().parents[2] / "configs/rsi/calibration"
TH = json.loads((CAL / "K8.json").read_text(encoding="utf-8"))  # rsi-3 decision semantics, complete config pinned
PROD = B.thresholds()  # production thresholds (K11)
K1 = dict(B.DEFAULT_THRESHOLDS, **json.loads(
    (pathlib.Path(B.__file__).resolve().parents[2] / "configs/rsi/calibration/K1.json").read_text(encoding="utf-8")))
# K1: the earlier calibrated base (flat jump-tier gain gate, all-row ranking, no tool margin); pins legacy semantics.


def example(tier, evidence, per_row=None, holdout=None, th=None):
    """Spec 5.2 example: new-device error -25 %, old-device error +50 %, cumulative metric slightly worse."""
    parent = entry("parent", "parent", new=100.0, old=10.0, all_=20.0,
                   per_row_new=None if per_row is None else per_row[0], holdout=None if holdout is None else holdout[0])
    plain = entry("plain", new=99.0, old=10.0, all_=19.99, holdout=None if holdout is None else holdout[0])
    tool = entry("branch", new=75.0, old=15.0, all_=20.5,
                 per_row_new=None if per_row is None else per_row[1], holdout=None if holdout is None else holdout[1])
    return decide([parent, plain, tool], report(tier, evidence), REG, TH if th is None else th)


def test_example_jump_strong_launches():
    d = example("jump", "strong", th=K1)
    assert d["top"] == "branch"
    assert "branch" not in d["blocked"]  # 1.5x is inside the 2x cap
    assert "plain" in d["gated"]  # plain improves new rows by 1 % only, below 20 %


def test_example_jump_strong_k8_tradeoff_blocks():
    # K8 (jump_rule tradeoff, k 1): new-row gain 25 % allows old +25 %; old +50 % is blocked. No flat 20 % gate,
    # so plain (new -1 %, old unchanged) is eligible and comes first.
    d = example("jump", "strong")
    assert "branch" in d["blocked"] and "rule tradeoff" in d["blocked"]["branch"]
    assert d["top"] == "plain" and d["eligible"] == ["plain"]


def test_example_mild_blocks():
    d = example("mild", "strong")
    assert "branch" in d["blocked"] and f"+{TH['mild_old_tolerance']:.1%}" in d["blocked"]["branch"]
    assert d["top"] == "plain"  # plain is better than the parent on all rows


def test_example_jump_weak_needs_support():
    rows_p, bad = [100, 100, 100, 100], [70, 110, 120, 60]
    d = example("jump", "weak", per_row=(rows_p, bad), holdout=(5.0, 4.0), th=K1)
    assert "branch" in d["gated"] and "5.3" in d["gated"]["branch"]
    good = [70, 80, 120, 60]
    d = example("jump", "weak", per_row=(rows_p, good), holdout=(5.0, 4.0), th=K1)
    assert d["top"] == "branch"
    d = example("jump", "weak", per_row=(rows_p, good), holdout=(5.0, 6.0), th=K1)  # holdout disagrees
    assert d["top"] is None


def test_example_jump_weak_k8_tradeoff_blocks_before_support():
    # K8: the old-row tradeoff blocks branch before the 5.3 support check, whatever the per-row support;
    # plain (old unchanged, all rows better) needs no support and is chosen in all three variants.
    rows_p = [100, 100, 100, 100]
    for rows, hold in (([70, 110, 120, 60], (5.0, 4.0)), ([70, 80, 120, 60], (5.0, 4.0)), ([70, 80, 120, 60], (5.0, 6.0))):
        d = example("jump", "weak", per_row=(rows_p, rows), holdout=hold)
        assert "branch" in d["blocked"] and "rule tradeoff" in d["blocked"]["branch"]
        assert d["top"] == "plain"


def test_jump_old_cap_blocks():
    parent = entry("parent", "parent", new=100, old=10)
    tool = entry("branch", new=50, old=25)
    d = decide([parent, entry("plain", new=100, old=10), tool], report("jump", "strong"), REG, TH)
    assert "branch" in d["blocked"]


def test_disqualified_and_plain_gate():
    parent = entry("parent", "parent", new=10, old=10)
    plain = entry("plain", new=10.4, old=10.1)       # worse than parent: not eligible
    broken = entry("soup", new=1, old=1, qualified=False)
    tool = entry("l2sp", new=9, old=9.9)
    d = decide([parent, plain, broken, tool], report("mild", "strong"), REG, TH)
    assert "soup" in d["disqualified"]
    assert d["gated"]["plain"] == "not better than the parent"
    assert d["eligible"] == ["l2sp"]


def test_tool_ranks_behind_plain_unless_better():
    parent = entry("parent", "parent", new=10, old=10)
    plain = entry("plain", new=9, old=9)
    tool = entry("new_weight", new=9.5, old=9.5)
    d = decide([parent, plain, tool], report("mild", "strong"), REG, TH)
    assert d["eligible"] == ["plain", "new_weight"] and d["submit"] == ["plain", "new_weight"]


def test_weak_support_classification_needs_accuracy_and_f1():
    p = entry("parent", "parent", new=0.5, old=0.9, task=CLS, per_row_new=[1, 1, 1], holdout=0.4)
    c = entry("x", new=0.6, old=0.9, task=CLS, per_row_new=[0, 0, 1], holdout=0.3)
    p["metrics"]["new"] = {"metric": 0.5, "accuracy": 0.5}
    c["metrics"]["new"] = {"metric": 0.6, "accuracy": 0.4}
    assert not weak_support(c, p, CLS)["ok"]
    c["metrics"]["new"]["accuracy"] = 0.7
    assert weak_support(c, p, CLS)["ok"]


def platform(decision, local, remote):
    return {"parent_artifact_id": "art-parent", "metric": "rmse",
            "submitted": {n: {"artifact_id": f"art-{n}", "summary": {"metrics": {"rmse": remote[n]}}} for n in remote},
            "local": local, "history": {}, "options": {}}


def test_choose_override_when_model_picks_blocked():
    d = example("mild", "strong")  # branch blocked, plain eligible
    model = MockModel(replies=[json.dumps({"choice": "branch", "reason": "lower new error"})])
    out = choose(model, d, platform(d, {"plain": 19.99}, {"plain": 19.99}), calls=[])
    assert out["selected"] == "plain" and out["artifact_id"] == "art-plain"
    assert out["override"]["wanted"] == "branch"
    assert model.requests[0]["options"]["temperature"] == 0


def test_choose_keeps_parent_on_platform_mismatch():
    d = example("jump", "strong", th=K1)  # branch eligible under K1
    model = MockModel()
    out = choose(model, d, platform(d, {"branch": 20.5}, {"branch": 25.0}), calls=[])
    assert out["selected"] == "parent" and out["anomalies"]
    assert out["artifact_id"] == "art-parent"


def test_choose_accepts_eligible_pick():
    d = example("jump", "strong", th=K1)  # branch eligible under K1
    model = MockModel()
    out = choose(model, d, platform(d, {"branch": 20.5}, {"branch": 20.5000001}), calls=[])
    assert out["selected"] == "branch" and out["override"] is None and out["call"]["call_id"] == "mock-call-1"


def test_thresholds_file_values():
    # Production K11 = K10 (K8 + one submission, own Adam steps, holdout interpolation, unified regime rule,
    # mild old-row floor, medium-ranked mild tier, adaptive-share gentle variant) + structural tools disabled.
    TH = PROD
    assert TH["drift_ratio"] == 1.5 and TH["mild_old_tolerance"] == 0.05 and TH["jump_old_cap"] == 2.0
    assert TH["weak_shrink"] is False and TH["mild_rank"] == "medium" and TH["max_submit"] == 1
    assert TH["own_adam_steps"] is True and TH["interpolate_select"] == "holdout" and TH["regime_rule"] == "unified"
    assert TH["mild_old_floor"] == 2 and TH["disabled_tools"] == ["branch", "derived_branch", "regime_branch", "widen"]
    assert TH["jump_rule"] == "tradeoff" and TH["jump_tradeoff_k"] == 1.0 and TH["tool_margin"] == 0.005
    assert TH["new_focus"] is True and TH["new_focus_tool"] == "new_weight" and TH["new_focus_param"] == 10
    assert TH["new_focus_max_share"] == 0.15 and TH["round_budget_s"] == 420
    assert TH["new_focus_variants"] == [
        {"label": "gentle", "tool": "new_weight", "param": 10, "epochs": 2, "lr_scale": 0.1, "share": "sqrt",
         "lr_schedule": "cosine", "weight_average": "tail"},
        {"label": "strong", "tool": "new_weight", "param": 10, "epochs": 5, "lr_scale": 1.0}]
    assert TH["jump_new_gain"] == 0.2 and TH["evidence_strong"] == 30 and TH["evidence_medium"] == 10
    assert np.isclose(TH["platform_rel_tol"], 1e-3)


# ------------------------------------------------------------------ revised step 2 (any condition -> jump)

def b5(per_row, holdout, th=None):
    """Official B round 5 of formal evaluation 3: parent new 555.5 / old 438 (ratio 1.27), candidate new 5.9 and
    old +83 %; 4 new validation rows (weak evidence)."""
    parent = entry("parent", "parent", new=555.5, old=438.0, all_=440.0, per_row_new=per_row[0], holdout=holdout[0])
    plain = entry("plain", new=550.0, old=438.0, all_=439.9, per_row_new=per_row[0], holdout=holdout[0])
    cand = entry("wear_full", new=5.9, old=438.0 * 1.83, all_=800.0, per_row_new=per_row[1], holdout=holdout[1])
    rep = {"tier": "mild", "evidence": "weak", "flags": [], "drift_ratio": 1.27,
           "rows": {"new_validation": 4}}
    return decide([parent, plain, cand], rep, REG, TH if th is None else th)


def test_b5_jump_by_large_new_gain_with_support():
    d = b5(([560, 540, 570, 552], [5, 7, 6, 5]), (500.0, 20.0))
    assert d["tier"] == "jump" and any("cuts the new-row" in r for r in d["tier_reasons"])
    assert "wear_full" not in d["blocked"] and d["top"] == "wear_full"


def test_b5_without_support_keeps_parent():
    d = b5(([560, 540, 570, 552], [5, 700, 600, 5]), (500.0, 20.0), th=K1)  # only half the new rows improve
    assert d["tier"] == "jump" and d["top"] is None and "5.3" in d["gated"]["wear_full"]
    d = b5(([560, 540, 570, 552], [5, 7, 6, 5]), (500.0, 900.0), th=K1)  # holdout disagrees
    assert d["top"] is None


def test_b5_without_support_k8_falls_back_to_plain():
    # K8: wear_full still fails the 5.3 support check (gain ~99 % allows its old +83 %), but without the flat 20 %
    # gate plain (new -1 %, old unchanged, all rows better, no support needed) is eligible instead of the parent.
    d = b5(([560, 540, 570, 552], [5, 700, 600, 5]), (500.0, 20.0))
    assert d["tier"] == "jump" and "5.3" in d["gated"]["wear_full"] and d["top"] == "plain"
    d = b5(([560, 540, 570, 552], [5, 7, 6, 5]), (500.0, 900.0))
    assert "wear_full" in d["gated"] and d["top"] == "plain"


def test_tier_reasons_ratio_new_device_and_mild():
    parent = entry("parent", "parent", new=10, old=10)
    small = entry("plain", new=9, old=10)
    base = {"tier": "mild", "evidence": "strong", "flags": [], "drift_ratio": 1.0, "rows": {"new_validation": 40}}
    d = decide([parent, small], base, REG, TH)
    assert d["tier"] == "mild" and d["tier_reasons"] == ["no jump condition holds"]
    assert decide([parent, small], dict(base, drift_ratio=1.6), REG, TH)["tier"] == "jump"
    d = decide([parent, small], dict(base, flags=["new_device"]), REG, TH)
    assert d["tier"] == "jump" and "new_device" in d["tier_reasons"][0]
    assert decide([parent, small], dict(base, stage_worse=True), REG, TH)["tier"] == "jump"
    assert decide([parent, small], dict(base, drift_ratio=3.0, rows={"new_validation": 0}), REG, TH)["tier"] == "mild"


# ------------------------------------------------------------------ mild_rank option

def test_mild_rank_new_rows():
    """New rows 3 % better, old rows 3 % worse (inside a 5 % tolerance), all rows slightly worse:
    mild_rank "all" keeps the parent, mild_rank "new" launches the candidate."""
    parent = entry("parent", "parent", new=100.0, old=50.0, all_=60.0)
    plain = entry("plain", new=100.0, old=50.0, all_=60.0)
    cand = entry("tool", new=97.0, old=51.5, all_=60.6)
    rep = {"tier": "mild", "evidence": "strong", "flags": [], "drift_ratio": 1.0, "rows": {"new_validation": 40}}
    th = dict(TH, mild_old_tolerance=0.05, mild_rank="all")
    d = decide([parent, plain, cand], rep, REG, th)
    assert d["tier"] == "mild" and d["top"] is None and d["gated"]["tool"] == "not better than the parent"
    assert d["rank_basis"].startswith("all-row")
    th["mild_rank"] = "new"
    d = decide([parent, plain, cand], rep, REG, th)
    assert d["top"] == "tool" and d["rank_basis"].startswith("new-row") and "plain" in d["gated"]
    # The old-row block still applies under "new".
    worse = entry("tool", new=97.0, old=53.0, all_=61.0)  # old +6 % > 5 %
    assert "tool" in decide([parent, plain, worse], rep, REG, th)["blocked"]
    # Medium evidence blends new rows with the holdout error ratio, as in the jump tier.
    p2 = dict(parent, holdout=10.0)
    d = decide([p2, plain, dict(cand, holdout=9.0)], dict(rep, evidence="medium"), REG, th)
    assert d["top"] == "tool" and "holdout" in d["rank_basis"]
    # No new validation rows: ranking falls back to all rows.
    none = {k: dict(v) for k, v in (("loss", parent["loss"]), ("error", parent["error"]))}
    p3 = dict(parent, loss=dict(none["loss"], new=None), error=dict(none["error"], new=None))
    c3 = dict(cand, loss=dict(cand["loss"], new=None), error=dict(cand["error"], new=None))
    d = decide([p3, plain, c3], dict(rep, rows={"new_validation": 0}), REG, th)
    assert d["rank_basis"].startswith("all-row") and d["top"] is None
