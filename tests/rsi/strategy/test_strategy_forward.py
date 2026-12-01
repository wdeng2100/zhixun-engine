"""Forward ranking (threshold rank_forward): probe objects, the decision rules and the follow-up round."""
import numpy as np

from rsi.core.types import Dataset
from rsi.strategy import backend as B
from rsi.strategy import objects as O
from rsi.strategy.decide import decide
from rsi.strategy.race import race
from strategy_fakes import CLS, REG, FakeCore, entry, report, state

from rsi.core.types import TrainPlan

TH = dict(B.thresholds(), rank_forward=True, forward_probe=True)


def data(ids, y, role, new=None):
    n = len(ids)
    return Dataset(x=np.zeros((n, 2)), y=np.asarray(y, float), ids=list(ids), new=np.zeros(n, bool) if new is None else
                   np.asarray(new, bool), group=np.zeros(n, np.int64), role=role)


def test_object_key_reads_the_official_id_forms():
    assert O.object_key("xjtu_Bearing1_4_s000017") == "xjtu_Bearing1_4"
    assert O.object_key("fd001_train_u0071_c00001") == "fd001_train_u0071"
    assert O.object_key("gas_b02_001244") == "gas_b02"
    assert O.object_key("gt_2011_00001") == "gt_2011"
    assert O.object_key("plainname") == "plainname"


def test_probe_keeps_only_validation_objects_without_training_rows():
    train = data([f"dev_A_{i:03d}" for i in range(8)] + [f"dev_B_{i:03d}" for i in range(8)], np.zeros(16), "train")
    val = data([f"dev_B_{i:03d}" for i in range(8, 14)] + [f"dev_C_{i:03d}" for i in range(6)]
               + [f"dev_D_{i:03d}" for i in range(2)], np.zeros(14), "validation")
    info = O.probe(train, val)
    assert info["objects"] == ["dev_C"]            # dev_B has training rows, dev_D has too few rows
    assert int(info["mask"].sum()) == 6 and info["rows"] == {"dev_C": 6}


def test_probe_reports_ids_without_object_structure():
    train = data([f"r{i}" for i in range(10)], np.zeros(10), "train")
    val = data([f"v{i}" for i in range(10)], np.zeros(10), "validation")
    info = O.probe(train, val)
    assert info["objects"] == [] and "no object structure" in info["status"]


def test_forward_ratio_counts_every_object_the_same():
    parent = {"short_1": 240.0, "short_2": 390.0, "long": 710.0}
    shrunk = {"short_1": 120.0, "short_2": 130.0, "long": 781.0}
    out = O.forward_ratio(shrunk, parent, REG)
    assert abs(out["ratio"] - (0.5 + 130 / 390 + 1.1) / 3) < 1e-12
    assert out["worst_object"] == "long" and abs(out["worst"] - 1.1) < 1e-12 and out["better"] == 2


def fw(ratio, worst=None, objects=3, better=None):
    worst = ratio if worst is None else worst
    return {"ratio": ratio, "worst": worst, "worst_object": "obj", "best": ratio, "objects": objects,
            "better": objects if better is None else better, "per_object": {}}


def with_forward(e, ratio=None, worst=None):
    if ratio is not None:
        e["forward"] = fw(ratio, worst)
    return e


def parent_entry(new=None, old=10.0, all_=10.0):
    p = entry("parent", "parent", new=1.0 if new is None else new, old=old, all_=all_)
    if new is None:
        for key in ("error", "loss"):
            p[key]["new"] = None
        p["metrics"]["new"] = None
    p["object_loss"] = {"a": 1.0, "b": 1.0, "c": 1.0}
    p["probe"] = {"status": "ok", "objects": 3, "rows": 90}
    return p


def first_stage(e):
    for key in ("error", "loss"):
        e[key]["new"] = None
    e["metrics"]["new"] = None
    return e


def test_first_stage_ranks_by_probe_objects_not_by_pooled_rows():
    # "balanced" is worse on the pooled rows (dominated by one long object) but better on two of three objects.
    parent = parent_entry()
    plain = with_forward(first_stage(entry("plain", old=9.9, all_=9.9)), 0.99)
    balanced = with_forward(first_stage(entry("balanced", old=11.0, all_=11.0)), 0.60, worst=1.20)
    d = decide([parent, plain, balanced], report("mild", "weak"), REG, dict(TH, mild_old_tolerance=0.25))
    assert d["basis"] == "forward" and d["top"] == "balanced" and d["eligible"] == ["balanced", "plain"]
    legacy = decide([parent, plain, balanced], report("mild", "weak"), REG, dict(TH, rank_forward=False, mild_old_tolerance=0.25))
    assert legacy["top"] == "plain" and legacy.get("basis") != "forward"


def test_first_stage_gates_small_gains_and_a_spoiled_object():
    parent = parent_entry()
    tiny = with_forward(first_stage(entry("plain", old=10.0, all_=10.0)), 0.999)
    spoiled = with_forward(first_stage(entry("tool", old=10.0, all_=10.0)), 0.70, worst=1.60)
    d = decide([parent, tiny, spoiled], report("mild", "weak"), REG, TH)
    assert d["top"] is None
    assert "not better than the parent" in d["gated"]["plain"] and "exceeds x1.35" in d["gated"]["tool"]


def test_arrival_without_shift_keeps_probe_objects_from_getting_worse():
    # "strong" fits the new rows better but its probe objects get worse: the stage model would meet the next
    # unseen objects in a worse state, so it is gated; "plain" (both slightly better) is chosen.
    parent = parent_entry(new=70.0, old=51.3, all_=51.6)
    plain = with_forward(entry("plain", new=69.0, old=51.1, all_=51.4), 0.995)
    strong = with_forward(entry("strong", new=68.7, old=51.58, all_=51.85), 1.006)
    d = decide([parent, plain, strong], report("jump", "strong"), REG, TH)
    assert "strong" in d["gated"] and "probe objects worse" in d["gated"]["strong"]
    assert d["top"] == "plain"
    # A change inside the noise band is not adopted: the parent stays.
    faint = with_forward(entry("plain", new=69.9, old=51.25, all_=51.55), 0.999)
    d = decide([parent, faint], report("jump", "strong"), REG, TH)
    assert d["top"] is None and "not better than the parent" in d["gated"]["plain"]


def test_arrival_with_a_data_shift_allows_probe_loss_and_prefers_the_better_forward_value():
    # New rows improve by far more than forward_shift_gain: the data moved, a probe loss inside the cap is allowed.
    parent = parent_entry(new=627.0, old=681.0, all_=680.9)
    weighted = with_forward(entry("new_weight", new=84.0, old=675.0, all_=674.9), 1.00)
    refit = with_forward(entry("recent", new=20.0, old=870.0, all_=868.0), 0.46, worst=1.23)
    far = with_forward(entry("far", new=15.0, old=900.0, all_=898.0), 2.40, worst=4.0)
    d = decide([parent, weighted, refit, far], report("jump", "strong", flags=["new_device"]), REG, TH)
    assert d["eligible"][:2] == ["recent", "new_weight"]
    assert "data shift allowance" in d["gated"]["far"]


def test_arrival_never_adopts_a_candidate_that_is_worse_on_the_new_rows():
    parent = parent_entry(new=48.0, old=51.8, all_=51.7)
    worse_new = with_forward(entry("tool", new=48.5, old=51.0, all_=51.0), 0.97)
    d = decide([parent, worse_new], report("mild", "strong"), REG, TH)
    assert d["top"] is None and "new rows not better" in d["gated"]["tool"]


def test_without_probe_objects_the_table_ranks_as_before():
    parent = entry("parent", "parent", new=100.0, old=10.0, all_=20.0)
    plain = entry("plain", new=90.0, old=10.0, all_=19.0)
    a = decide([parent, plain], report("jump", "strong"), REG, TH)
    b = decide([parent, plain], report("jump", "strong"), REG, dict(TH, rank_forward=False))
    assert a["eligible"] == b["eligible"] == ["plain"] and a["basis"] == b["basis"] == "new"


def test_race_measures_probe_objects_and_fills_forward():
    core = FakeCore()
    B.use(core=core)
    try:
        ids_train = [f"dev_A_{i:03d}" for i in range(20)]
        ids_val = [f"dev_B_{i:03d}" for i in range(10)] + [f"dev_C_{i:03d}" for i in range(10)]
        train = data(ids_train, np.full(20, 100.0), "train")
        val = data(ids_val, np.concatenate([np.full(10, 10.0), np.full(10, 200.0)]), "validation")
        parent = state(bias=100.0)
        plans = [TrainPlan(tool="plain", params={"shift": 0.0}), TrainPlan(tool="lower", params={"shift": -60.0})]
        results = race(parent, train, val, REG, plans, 60.0, thresholds=TH)
    finally:
        B.use()
    by = {r["name"]: r for r in results}
    assert by["parent"]["probe"]["objects"] == 2 and set(by["parent"]["object_loss"]) == {"dev_B", "dev_C"}
    # parent errors 90 and 100; the lower model errors 30 and 160 -> ratios 1/3 and 1.6
    assert abs(by["lower"]["forward"]["ratio"] - (30 / 90 + 160 / 100) / 2) < 1e-9
    assert abs(by["plain"]["forward"]["ratio"] - 1.0) < 1e-9


class Shim:
    B = B

    def __init__(self, **th):
        self.th = dict(B.thresholds(), **th)


def follow(shim, rounds):
    from rsi.harness.submission import RoundRun
    return RoundRun.follow_info(shim, rounds)


def test_follow_round_needs_an_adopted_gain_and_respects_the_limit():
    won = {"round": 1, "stage": 0, "kind": "experiment", "selected": "plain", "gain": 0.04, "tools": ["plain", "calibrate"],
           "seconds": 20.0}
    assert follow(Shim(), [won]) is None                                   # off by default
    info = follow(Shim(stage_follow=2), [won])
    assert info["follow"] and info["tried"] == ["calibrate"] and info["after_round"] == 1
    assert follow(Shim(stage_follow=2), [dict(won, gain=0.002)]) is None   # gain below stage_follow_gain
    assert follow(Shim(stage_follow=2), [dict(won, selected="parent")]) is None
    assert follow(Shim(stage_follow=2), [dict(won, seconds=500.0)]) is None  # the round was too costly
    second = dict(won, round=2, follow=True)
    assert follow(Shim(stage_follow=2), [won, second]) is not None
    assert follow(Shim(stage_follow=1), [won, second]) is None
    # stage_follow_skip_rule: the adoption of a rule candidate gets no follow-up round; other adoptions still do.
    rules = dict(stage_follow=1, stage_follow_skip_rule=True, rule_candidates=[{"tool": "view_heads", "when": "always"}])
    assert follow(Shim(**rules), [dict(won, selected="view_heads")]) is None
    assert follow(Shim(**rules), [dict(won, selected="new_weight[strong]")]) is not None
    assert follow(Shim(**dict(rules, stage_follow_skip_rule=False)), [dict(won, selected="view_heads")]) is not None


def test_exam_stats_and_tail_gate_catch_a_worse_worst_row():
    rng = np.random.default_rng(0)
    keys = np.array([f"eng_{i:02d}" for i in range(12) for _ in range(40)], dtype=object)
    info = {"objects": sorted(set(keys.tolist())), "keys": keys}
    base = rng.normal(0.0, 20.0, size=len(keys))
    better = base * 0.8                              # every error a fifth smaller
    spoiled = base * 0.8
    spoiled[keys == "eng_03"] += 150.0               # one object badly over-estimated
    good = O.exam_stats(better, base, info, seed=1)
    bad = O.exam_stats(spoiled, base, info, seed=1)
    assert good["penalty_log_median"] > 0 and good["rmse_gain_median"] > 0.15
    assert bad["penalty_log_p10"] < -1.0
    assert O.exam_stats(better, base, {"objects": info["objects"][:3], "keys": keys}) is None   # too few objects

    from rsi.strategy.decide import tail_gate
    parent = {"signed_all": base, "probe_info": info}
    th = dict(TH, tail_guard=True)
    rep = {"target": {"std": 80.0}}
    assert tail_gate({"signed_all": better}, parent, rep, th)[1] is None
    stats, why = tail_gate({"signed_all": spoiled}, parent, rep, th)
    assert why is not None and "worse than the parent" in why and stats["scale"] == 10.0
    assert tail_gate({"signed_all": spoiled}, parent, rep, dict(TH, tail_guard=False)) == (None, None)


def test_choice_margin_offers_the_model_only_candidates_near_the_first_choice():
    from rsi.strategy.decide import choose
    from rsi.strategy.llm import MockModel
    decision = {"eligible": ["affine", "history:old"], "top": "affine", "ranks": {"affine": 0.42, "history:old": 0.94},
                "tier": "mild", "evidence": "weak", "metric": "rmse"}
    platform = {"parent_artifact_id": "P", "metric": "rmse",
                "submitted": {"affine": {"artifact_id": "A1", "summary": {"metrics": {"rmse": 784.0}}}},
                "local": {"affine": 784.0}, "history": {"history:old": "H1"}, "options": {}}
    wants_old = MockModel(['{"choice": "history:old", "reason": "lower pooled error"}'])
    out = choose(wants_old, decision, dict(platform), thresholds=dict(TH, choice_margin=0.02), calls=[])
    assert out["selected"] == "affine" and out["options"] == ["affine"] and out["beyond_margin"] == ["history:old"]
    free = MockModel(['{"choice": "history:old", "reason": "lower pooled error"}'])
    out = choose(free, decision, dict(platform), thresholds=dict(TH), calls=[])
    assert out["selected"] == "history:old"          # without the margin every eligible candidate is offered


# ---------------------------------------------------------------- fresh ties (classification, arrival rounds)

FRESH = dict(B.thresholds(), fresh_ties=True, rule_candidates=[{"tool": "view_heads", "when": "always"}])


def cls(name, kind="train", new=1.0, old=0.01, all_=0.99):
    """Classification entry: ``new`` and ``all_`` are the primary metric, ``old`` the old-row error rate."""
    e = entry(name, kind, new=new, old=old, all_=all_, task=CLS)
    e["error"]["new"] = 1.0 - new
    return e


def test_fresh_ties_adopt_the_candidate_fitted_on_the_new_rows_when_nothing_beats_the_parent():
    # The parent already gets the few new validation rows right, so no candidate can measure better. With
    # fresh_ties the rule candidate fitted on the new rows replaces it; without the threshold the parent stays.
    rows = [cls("parent", "parent"), cls("plain"), cls("view_heads")]
    for tier in ("mild", "jump"):
        d = decide(rows, report(tier, "weak"), CLS, FRESH)
        assert d["top"] == "view_heads" and d["eligible"] == ["view_heads"] and d["submit"] == ["view_heads"]
        assert d["fresh"]["selected"] == "view_heads" and d["fresh"]["candidates"] == ["plain", "view_heads"]
        assert "view_heads" not in d["gated"] and "plain" in d["gated"]
        assert decide(rows, report(tier, "weak"), CLS, dict(FRESH, fresh_ties=False))["top"] is None
    # The lower all-row loss goes first, whatever the tool.
    d = decide([cls("parent", "parent"), cls("plain", all_=0.992), cls("view_heads")], report("mild", "weak"), CLS, FRESH)
    assert d["top"] == "plain"


def test_fresh_ties_leave_out_candidates_with_a_measured_loss_and_never_displace_a_real_winner():
    parent = cls("parent", "parent")
    worse_new = cls("plain", new=0.9)                       # a new row lost
    worse_old = cls("view_heads", old=0.02)                 # old rows clearly worse (allowance 5 % of 0.01)
    d = decide([parent, worse_new, worse_old], report("mild", "weak"), CLS, FRESH)
    assert d["top"] is None and "fresh" not in d
    # A candidate that really beats the parent (all-row ranking under weak evidence) is chosen by the table as
    # before; the tied one stays gated.
    better = cls("class_balance", new=1.0, old=0.005, all_=0.995)
    d = decide([parent, cls("view_heads"), better], report("mild", "weak"), CLS, FRESH)
    assert d["top"] == "class_balance" and "fresh" not in d and "view_heads" in d["gated"]
    # Earlier artifacts and regression tasks stay outside the rule.
    d = decide([parent, cls("history:r1", kind="history")], report("mild", "weak"), CLS, FRESH)
    assert d["top"] is None
    reg = [entry("parent", "parent", new=5.0, old=5.0, all_=5.0), entry("plain", new=5.0, old=5.0, all_=5.0)]
    assert decide(reg, report("mild", "weak"), REG, FRESH)["top"] is None


def test_fresh_ties_under_forward_ranking_allow_a_probe_loss_inside_the_tolerance():
    th = dict(FRESH, rank_forward=True, forward_probe=True)
    parent = cls("parent", "parent")
    parent["object_loss"] = {"batch_2": 0.06}
    parent["probe"] = {"status": "ok", "objects": 1, "rows": 1244}
    near = with_forward(cls("view_heads"), 1.02)            # one or two probe rows worse: inside 5 %
    far = with_forward(cls("plain"), 1.08)
    d = decide([parent, near, far], report("mild", "weak"), CLS, th)
    assert d["basis"] == "forward" and d["top"] == "view_heads" and d["fresh"]["candidates"] == ["view_heads"]
    assert "probe objects worse" in d["fresh"]["was_gated"]
    d = decide([parent, far], report("mild", "weak"), CLS, th)
    assert d["top"] is None


def test_fresh_ties_apply_only_to_the_round_in_which_rows_arrive():
    rows = [cls("parent", "parent"), cls("plain"), cls("view_heads")]
    follow = dict(report("mild", "weak"), retry={"follow": True, "last_selected": "plain"})
    d = decide(rows, follow, CLS, FRESH)
    assert d["top"] is None and "fresh" not in d      # same stage, data unchanged: the parent already has these rows
    assert decide(rows, report("mild", "weak"), CLS, FRESH)["top"] == "view_heads"


def test_rule_first_puts_rule_candidates_ahead_of_plain_on_equal_values_and_inside_the_tool_margin():
    th = dict(B.thresholds(), rule_candidates=[{"tool": "view_heads", "when": "always"}], tool_margin=0.005)
    parent = entry("parent", "parent", new=100.0, old=10.0, all_=20.0)
    plain = entry("plain", new=90.0, old=10.0, all_=19.0)
    heads = entry("view_heads", new=90.0, old=10.0, all_=19.0)
    other = entry("soup", new=90.0, old=10.0, all_=19.0)
    assert decide([parent, plain, heads, other], report("jump", "strong"), REG, th)["eligible"][0] == "plain"
    d = decide([parent, plain, heads, other], report("jump", "strong"), REG, dict(th, rule_first=True))
    assert d["eligible"] == ["view_heads", "plain", "soup"]
    # Inside the tool margin (0.2 % better than plain): held behind plain without the threshold, first with it.
    heads = entry("view_heads", new=89.8, old=10.0, all_=19.0)
    assert decide([parent, plain, heads], report("jump", "strong"), REG, th)["top"] == "plain"
    assert decide([parent, plain, heads], report("jump", "strong"), REG, dict(th, rule_first=True))["top"] == "view_heads"
    # A plain that is really better stays first.
    plain = entry("plain", new=80.0, old=10.0, all_=18.0)
    assert decide([parent, plain, heads], report("jump", "strong"), REG, dict(th, rule_first=True))["top"] == "plain"


def affine_entry(name, ratio, worst, new, applied=True):
    """A trained output_affine candidate whose pair was (or was not) picked on the probe objects."""
    from types import SimpleNamespace
    e = with_forward(entry(name, tool="output_affine", new=new, old=10.0, all_=10.0), ratio, worst)
    e["trained"] = SimpleNamespace(history=[{"post": "output_affine", "applied": applied, "ratio": ratio}])
    return e


def test_affine_gate_holds_a_small_re_pick_on_the_probe_objects_in_a_weak_arrival_round():
    # The rsi-8 platform round 5: four new validation rows, the re-picked pair 3.7 % better on the probe objects
    # with one object at x1.34, ranked 0.9066 (eligible without the gate).
    parent = parent_entry(new=43.18)
    picked = affine_entry("output_affine", 0.963, 1.34, new=31.8)
    th = dict(TH, affine_gate_gain=0.05, affine_gate_worst=1.2)
    assert decide([parent, picked], report("mild", "weak"), REG, TH)["top"] == "output_affine"
    d = decide([parent, picked], report("mild", "weak"), REG, th)
    assert d["top"] is None and "less than 5.0%" in d["gated"]["output_affine"]
    # A clear gain passes; a clear gain with a spoiled object does not.
    assert decide([parent, affine_entry("output_affine", 0.90, 1.10, new=31.8)], report("mild", "weak"), REG,
                  th)["top"] == "output_affine"
    d = decide([parent, affine_entry("output_affine", 0.90, 1.30, new=31.8)], report("mild", "weak"), REG, th)
    assert d["top"] is None and "cap x1.2" in d["gated"]["output_affine"]


def test_affine_gate_leaves_the_first_stage_other_tools_and_unlisted_evidence_alone():
    th = dict(TH, affine_gate_gain=0.05, affine_gate_worst=1.2)
    # First stage (no new rows): the 0.466-type adoption is ranked as before.
    first = affine_entry("output_affine", 0.97, 1.30, new=1.0)
    first_stage(first)
    assert decide([parent_entry(), first], report("mild", "weak"), REG, th)["top"] == "output_affine"
    parent = parent_entry(new=43.18)
    # A pair that was not applied, or another tool, is not a re-pick on the probe objects.
    kept = affine_entry("output_affine", 0.963, 1.34, new=31.8, applied=False)
    other = with_forward(entry("object_balance", new=31.8, old=10.0, all_=10.0), 0.963, 1.34)
    assert decide([parent, kept], report("mild", "weak"), REG, th)["top"] == "output_affine"
    assert decide([parent, other], report("mild", "weak"), REG, th)["top"] == "object_balance"
    # Evidence outside affine_arrival_evidence (default ["weak"]) is ranked as before.
    picked = affine_entry("output_affine", 0.963, 1.34, new=31.8)
    assert decide([parent, picked], report("mild", "medium"), REG, th)["top"] == "output_affine"
    d = decide([parent, picked], report("mild", "medium"), REG, dict(th, affine_arrival_evidence=["weak", "medium"]))
    assert d["top"] is None
