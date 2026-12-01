import re
from pathlib import Path

import numpy as np
import pytest

from rsi.core.types import TrainPlan
from rsi.tools import describe, registry

from tools_synth import HARD_PAIR, REGIME_COL, SKEW_COL

REQUIRED = ["plain", "new_weight", "replay_mix", "class_balance", "recency", "l2sp", "freeze", "interpolate",
            "soup", "solve_output", "branch", "confusion_pair", "derived_branch", "regime_branch",
            "calibrate", "asymmetric_loss", "widen", "object_balance", "output_affine", "view_heads",
            "boost_residual", "new_shift", "new_shift_half"]
KNOWN_SYMPTOMS = {"skewed_features", "confusion_pair", "regime_columns", "new_device", "capacity_limited",
                  "monotone_residual", "low_new_share", "class_imbalance", "temporal_drift", "one_sided_error",
                  "object_imbalance", "unseen_objects", "unseen_gap"}


def test_registry_complete_and_metadata():
    reg = registry()
    assert sorted(reg) == sorted(REQUIRED)
    for name, t in reg.items():
        assert t.name == name
        assert 0 < len(t.summary) <= 200
        assert t.risks
        assert set(t.symptoms) <= KNOWN_SYMPTOMS
        for p, spec in t.params.items():
            assert {"type", "range", "default"} <= set(spec), (name, p)


def test_describe_length():
    tools = list(registry().values())
    for mc in (1200, 600, 300):
        assert len(describe(tools, max_chars=mc)) <= mc
    full = describe(tools[:3], max_chars=1200)
    assert "plain" in full and "params" in full
    assert len(describe(tools)) <= 1200


def test_all_param_defaults_in_range():
    for t in registry().values():
        vals, clipped = t.resolve({})
        assert clipped == {}
        for p, spec in t.params.items():
            if spec["type"] in ("int", "float"):
                assert spec["range"][0] <= vals[p] <= spec["range"][1]


def _one(tool, ctx, **kw):
    plans = registry()[tool].plans(ctx, **kw)
    assert len(plans) == 1 and isinstance(plans[0], TrainPlan)
    assert plans[0].tool == tool
    return plans[0]


def test_plain(cls_ctx):
    p = _one("plain", cls_ctx)
    assert p.epochs == 5 and p.learning_rate is None and p.sample_weight is None and p.branch is None
    assert p.freeze == () and p.widen == 0 and p.post == [] and p.members == 1
    p2 = _one("plain", cls_ctx, lr_scale=2.0, epochs=3)
    assert p2.learning_rate == pytest.approx(0.006) and p2.epochs == 3


def test_new_weight(cls_ctx):
    p = _one("new_weight", cls_ctx, new_weight=5.0)
    w, new = p.sample_weight, cls_ctx.train.new
    assert len(w) == len(new) and abs(w.mean() - 1) < 1e-9
    assert w[new].mean() / w[~new].mean() == pytest.approx(5.0)


def test_replay_mix(cls_ctx):
    p = _one("replay_mix", cls_ctx, new_fraction=0.4)
    w, new = p.sample_weight, cls_ctx.train.new
    assert w[new].sum() / w.sum() == pytest.approx(0.4)


def test_class_balance(cls_ctx, reg_ctx):
    p = _one("class_balance", cls_ctx, power=1.0)
    assert len(p.class_weight) == 4
    assert registry()["class_balance"].plans(reg_ctx) == []


def test_recency(cls_ctx):
    p = _one("recency", cls_ctx, decay=0.5)
    g = cls_ctx.train.group
    assert p.sample_weight[g == 2].mean() > p.sample_weight[g == 0].mean()


def test_l2sp_freeze(cls_ctx):
    assert _one("l2sp", cls_ctx, strength=0.1).l2sp == pytest.approx(0.1)
    assert _one("freeze", cls_ctx, mode="input_layer").freeze == ("w1", "b1")
    assert _one("freeze", cls_ctx, mode="output_layer").freeze == ("w2", "b2")
    p = _one("freeze", cls_ctx, mode="bogus")
    assert p.freeze == ("w1", "b1") and "mode" in p.params["clipped"]


def test_post_tools(cls_ctx):
    p = _one("interpolate", cls_ctx, alphas=[0.3, 0.6, 1.5])
    assert p.post == [{"op": "interpolate", "alphas": [0.3, 0.6, 1.0]}]
    held = _one("interpolate", cls_ctx, select="holdout")
    assert held.post == [{"op": "interpolate", "alphas": [0.25, 0.5, 0.75, 1.0], "select": "holdout"}]
    assert p.params["clipped"]["alphas"]["used"] == [0.3, 0.6, 1.0]
    p = _one("solve_output", cls_ctx, ridge=0.01)
    assert p.post == [{"op": "solve_output", "ridge": 0.01}]
    assert _one("soup", cls_ctx, members=3).members == 3


def test_branch(cls_ctx):
    p = _one("branch", cls_ctx, hidden=12, new_weight=4.0)
    assert p.branch.hidden == 12 and p.branch.derived == [] and p.branch.regime_columns is None
    assert p.early_stop["source"] == "holdout"
    assert p.sample_weight[cls_ctx.train.new].mean() > p.sample_weight[~cls_ctx.train.new].mean()
    big = _one("branch", cls_ctx, hidden=500)
    assert big.branch.hidden == 64 and big.params["clipped"]["hidden"] == {"given": 500, "used": 64}


def test_derived_and_regime_branch(cls_ctx):
    p = _one("derived_branch", cls_ctx)
    assert p.branch.derived == ["arcsinh"] and p.params["skewed_columns"] == [SKEW_COL]
    p = _one("regime_branch", cls_ctx)
    assert p.branch.regime_columns == [REGIME_COL]


def test_branch_tools_inapplicable():
    rng = np.random.default_rng(0)
    from tools_synth import make_reg_data, fit_parent_reg
    from rsi.tools import ToolContext
    ds = make_reg_data()
    ds.x = rng.normal(size=ds.x.shape)
    ctx = ToolContext(parent=fit_parent_reg(ds), train=ds, val=ds, task=None, report={}, budget_s=10)
    reg = registry()
    assert reg["derived_branch"].plans(ctx) == []
    assert reg["regime_branch"].plans(ctx) == []


def test_confusion_pair(cls_ctx, reg_ctx):
    p = _one("confusion_pair", cls_ctx, boost=3.0)
    cw = p.class_weight
    assert p.params["pair"] == list(HARD_PAIR) and p.params["pair_names"] == ["c0", "c1"]
    assert cw[0] == cw[1] > cw[2] == cw[3]
    assert cw[0] / cw[2] == pytest.approx(3.0)
    assert len(p.sample_weight) == len(cls_ctx.train.y) and p.sample_weight.max() > p.sample_weight.min()
    assert registry()["confusion_pair"].plans(reg_ctx) == []


def test_regression_only_tools(reg_ctx, cls_ctx):
    assert _one("calibrate", reg_ctx).calibration == "monotone"
    p = _one("asymmetric_loss", reg_ctx, over=2.0, under=0.8)
    assert p.loss == {"kind": "asymmetric", "over": 2.0, "under": 0.8}
    for t in ("calibrate", "asymmetric_loss"):
        assert registry()[t].plans(cls_ctx) == []


def test_widen_clip(cls_ctx):
    p = _one("widen", cls_ctx, extra=8)
    assert p.widen == 8
    p = _one("widen", cls_ctx, extra=64)
    h = cls_ctx.parent.trunk["w1"].shape[1]
    assert h + p.widen <= 128 and p.widen == 64
    assert _one("widen", cls_ctx, extra=1000).widen == 64   # range clip


def test_widen_respects_hidden_cap(cls_ctx):
    from dataclasses import replace
    d = cls_ctx.parent.trunk["w1"].shape[0]
    h = 120
    trunk = {"w1": np.zeros((d, h)), "b1": np.zeros(h), "w2": np.zeros((h, 4)), "b2": np.zeros(4)}
    parent = replace(cls_ctx.parent, trunk=trunk)
    ctx = type(cls_ctx)(parent=parent, train=cls_ctx.train, val=cls_ctx.val, task=cls_ctx.task, report={}, budget_s=1)
    p = registry()["widen"].plans(ctx, extra=30)[0]
    assert p.widen == 8 and p.params["clipped"]["extra"] == {"given": 30, "used": 8}


def test_clipping_and_ignored(cls_ctx):
    p = _one("new_weight", cls_ctx, new_weight=1000, epochs=999, lr_scale=-1, bogus=1)
    assert p.params["new_weight"] == 30.0 and p.epochs == 30
    c = p.params["clipped"]
    assert c["new_weight"] == {"given": 1000, "used": 30.0}
    assert c["epochs"]["used"] == 30 and c["lr_scale"]["used"] == pytest.approx(0.1)
    assert c["_ignored"] == ["bogus"]
    p = _one("new_weight", cls_ctx, new_weight="abc")
    assert p.params["new_weight"] == 4.0 and "new_weight" in p.params["clipped"]


def test_unclipped_has_no_clipped_key(cls_ctx):
    assert "clipped" not in _one("new_weight", cls_ctx).params


def test_source_has_no_dataset_specific_names():
    root = Path(__file__).resolve().parents[3] / "rsi" / "tools"
    banned = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene", "dataset_key",
              "bearing", "turbine", "cmapss", "gas_sensor_drift"]
    hits = []
    for f in root.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        for b in banned:
            if re.search(b, text, re.IGNORECASE):
                hits.append((f.name, b))
    assert hits == []


def _with_ext(ctx, spec):
    from dataclasses import replace
    return type(ctx)(parent=replace(ctx.parent, extension={"spec": spec, "params": {}, "fixed": {}}),
                     train=ctx.train, val=ctx.val, task=ctx.task, report={}, budget_s=1)


def test_derived_columns_in_branch_spec(cls_ctx):
    p = _one("derived_branch", cls_ctx)
    assert p.branch.derived_columns == [SKEW_COL] and p.params["skewed_columns"] == [SKEW_COL]
    assert p.params["continue_branch"] is False


def test_continue_existing_branch(cls_ctx):
    ctx = _with_ext(cls_ctx, {"branch": {"hidden": 6}})
    for t in ("branch", "derived_branch", "regime_branch"):
        p = _one(t, ctx, hidden=20)
        assert p.params["continue_branch"] is True and p.branch is not None
        assert p.branch.hidden == 6
    assert _one("branch", cls_ctx).params["continue_branch"] is False


def test_continue_calibration_and_exclusive_post(reg_ctx):
    assert _one("calibrate", reg_ctx).params["continue_calibration"] is False
    ctx = _with_ext(reg_ctx, {"calibration": {"kind": "monotone"}})
    p = _one("calibrate", ctx)
    assert p.params["continue_calibration"] is True and p.calibration == "monotone"
    for plan in registry()["solve_output"].plans(ctx):
        assert plan.calibration is None
