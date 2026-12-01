"""View heads when a class skips stages (rsi.core.addon_view ops absent_shift, prior_power, row_weights).

absent_shift (M1) moves the training rows of a class without recent rows along the measured shift before the heads
are fitted; prior_power (M2) multiplies the fused probabilities by per-class factors from the recent class shares.
Both are off unless the op names them."""
from __future__ import annotations

import numpy as np
import pytest

from core_helpers import parent, rows, take
from rsi.core import addon_view, forward, train
from rsi.core.checkpoint import clone_state
from rsi.core.exporting import export
from rsi.core.predictor import Predictor
from rsi.core.types import TrainPlan

POST = [{"op": "view_heads"}]


@pytest.fixture(scope="module")
def absent():
    """Parent with heads chosen on batch 1; stage 1 adds 300 rows of batch 2 without Ethanol (the absent class);
    validation: the other batch-2 rows without Ethanol, plus the Ethanol rows of batch 2 as the return exam."""
    base = parent("A")
    tr, va = rows("A", "train"), rows("A", "validation")
    heads = train(base, tr, TrainPlan(tool="view_heads", params={}, epochs=3, post=POST), val=va).state
    gone = base.meta["classes"].index("Ethanol")
    order = np.random.default_rng(7).permutation(len(va.y))
    others = order[va.y[order] != gone]
    part = take(va, np.sort(others[:300]))
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, part.x]), np.concatenate([tr.y, part.y])
    cum.ids = tr.ids + part.ids
    cum.new = np.concatenate([np.zeros(len(tr.y), bool), np.ones(len(part.y), bool)])
    cum.group = cum.new.astype(np.int64)
    val = take(va, np.sort(others[300:]))
    val.new, val.group = np.ones(len(val.y), bool), np.ones(len(val.y), np.int64)
    back = take(va, np.flatnonzero(va.y == gone))
    return heads, cum, val, back, gone


def _run(heads, cum, val, op, weight=None):
    return addon_view.view_heads(heads, cum, weight, val, dict({"op": "view_heads"}, **op), {"parent": heads, "train": cum})


def test_selection_loop_with_a_prior_gives_the_classes_of_fuse():
    rng = np.random.default_rng(11)
    n, c = 300, 6
    for _ in range(40):
        p = rng.dirichlet(np.ones(c) * rng.choice([0.2, 1.0, 4.0]), size=n)
        q = rng.dirichlet(np.ones(c), size=n)
        odds = rng.normal(0, 3, size=n)
        prior = np.exp(rng.normal(0, 1.5, size=c))
        a, b = sorted(rng.choice(c, size=2, replace=False).tolist())
        cf, share = float(rng.choice([0.0, 0.25, 0.75])), float(rng.choice([0.0, 0.4, 0.9]))
        want = addon_view.fuse(p, np.log(q), cf, (a, b), odds, share, prior=prior).argmax(1)
        out = (1 - cf) * p + cf * q if cf else p
        top = out.argmax(1)
        base = (out * prior).argmax(1)
        got = base if not share else addon_view._pair_hat(top, *addon_view._gate_rows(out, top, (a, b)), (a, b),
                                                          addon_view._sigmoid(odds), share, prior, base)
        assert np.array_equal(got, want)
    p = rng.dirichlet(np.ones(c), size=n)
    assert addon_view.fuse(p, None, 0.0, None, None, 0.0) is p                        # no prior: identity as before
    assert np.allclose(addon_view.fuse(p, None, 0.0, None, None, 0.0, prior=np.ones(c)), p)


def test_class_prior_factors():
    n = 4
    y = np.repeat([0, 1, 2, 3], 25)
    gf = np.where(np.arange(100) % 2 == 0, 1, 0)
    gf[y == 3] = 0                                   # class 3: no row at the latest stage
    yv, gv = np.array([0, 1, 2] * 4), np.ones(12, np.int64)
    w, info = addon_view._class_prior(y, gf, yv, gv, n, 1, np.zeros(0, np.intp), 1.0, 1.0, "all", 20)
    k_recent = np.bincount(np.concatenate([y[gf == 1], yv]), minlength=n)
    want = ((k_recent + 1) / (k_recent.sum() + n)) / ((np.bincount(y, minlength=n) + 1) / (100 + n))
    assert np.allclose(w, want) and w[3] < 0.1 and info["recent_counts"][3] == 0
    half, _ = addon_view._class_prior(y, gf, yv, gv, n, 1, np.zeros(0, np.intp), 0.5, 1.0, "all", 20)
    assert np.allclose(half, np.sqrt(want))
    only, _ = addon_view._class_prior(y, gf, yv, gv, n, 1, np.zeros(0, np.intp), 1.0, 1.0, "absent", 20)
    assert np.allclose(only[:3], 1.0) and only[3] == pytest.approx(want[3])
    none, info = addon_view._class_prior(y, gf, yv, gv, n, 1, np.zeros(0, np.intp), 1.0, 1.0, "all", 100)
    assert none is None and "recent rows" in info["why"]
    # Stage 0: the validation objects without a training row stand for the recent rows.
    w0, info = addon_view._class_prior(y, np.zeros(100, np.int64), np.repeat([0, 1, 2, 3], 10), np.zeros(40, np.int64),
                                       n, 0, np.arange(30), 1.0, 1.0, "all", 20)
    assert info["rows"] == 30 and w0[3] < w0[0]


def test_absent_rows_move_only_classes_without_recent_rows():
    rng = np.random.default_rng(3)
    shift = np.array([0.4, -0.2, 0.0, 0.3])
    y = np.concatenate([np.repeat([0, 1, 2], 30), np.repeat([0, 1], 30)])
    gf = np.concatenate([np.zeros(90, np.int64), np.full(60, 2)])
    x = np.exp(rng.normal(0, 0.05, size=(150, 4)) + y[:, None] * 0.5)
    x[gf == 2] *= np.exp(shift)
    moved_x, info = addon_view._absent_rows(x, y, gf, None, None, None, 3, 1e-6, 1.0, 1)
    assert set(info) == {2} and info[2]["moved"] and info[2]["last_stage"] == 0 and info[2]["classes"] == 2
    assert np.array_equal(moved_x[y != 2], x[y != 2])
    assert np.allclose(np.median(np.log(moved_x[y == 2] / x[y == 2]), 0), shift, atol=0.05)
    same, info = addon_view._absent_rows(x, y, gf, None, None, None, 3, 1e-6, 1.0, 3)    # two stages back: gap 3 not met
    assert same is x and not info


def test_absent_shift_and_prior_on_the_official_rows(absent):
    heads, cum, val, back, gone = absent
    plain, rec0 = _run(heads, cum, val, {})
    off, _ = _run(heads, cum, val, {"absent_shift": 0.0, "prior_power": 0.0})              # zero is off, bit for bit
    assert set(off.extension["fixed"]) == set(plain.extension["fixed"])
    assert all(np.array_equal(off.extension["fixed"][k], plain.extension["fixed"][k]) for k in plain.extension["fixed"])
    assert "absent_shift" not in rec0 and "prior" not in rec0
    m1, rec1 = _run(heads, cum, val, {"absent_shift": 1.0})
    assert rec1["absent_shift"]["Ethanol"]["moved"] and rec1["absent_shift"]["Ethanol"]["last_stage"] == 0
    assert "view_prior" not in m1.extension["fixed"]
    m2, rec2 = _run(heads, cum, val, {"prior_power": 1.0})
    factors = rec2["prior"]["factors"]
    assert rec2["prior"]["recent_counts"][gone] == 0 and factors[gone] == min(factors) and factors[gone] < 0.05
    assert m2.extension["spec"]["view"]["prior"] is True and m2.extension["fixed"]["view_prior"].shape == (6,)
    # The prior lowers the absent class everywhere: on its own returning rows too (the conflict M1 works against).
    p_plain, p_m2 = forward.predict(plain, back.x), forward.predict(m2, back.x)
    assert (p_m2[:, gone] <= p_plain[:, gone] + 1e-12).mean() > 0.9
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "prior_power": 3}, "classification")
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "prior_classes": "some"}, "classification")
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "absent_shift": -1}, "classification")


def test_a_prior_alone_is_stored_and_the_single_row_path_agrees(absent, tmp_path):
    heads, cum, val, back, gone = absent
    m2, _ = _run(heads, cum, val, {"prior_power": 1.0})
    alone = clone_state(m2)
    alone.extension["spec"]["view"] = dict(alone.extension["spec"]["view"], c_full=0.0, share=0.0)
    x = np.concatenate([val.x[:40], back.x[:20]])
    for state in (m2, alone):
        batch = forward.predict(state, x)
        single = np.concatenate([forward.predict(state, x[i:i + 1]) for i in range(len(x))])
        assert np.allclose(single, batch, rtol=0, atol=1e-11) and np.allclose(batch.sum(1), 1.0)
    net = forward.predict(addon_view._strip(alone), x)
    want = net * alone.extension["fixed"]["view_prior"]
    assert np.allclose(forward.predict(alone, x), want / want.sum(1, keepdims=True), atol=1e-12)
    plan = TrainPlan(tool="view_heads", params={}, epochs=1, post=[{"op": "view_heads", "prior_power": 1.0}])
    trained = train(heads, cum, plan, val=val)
    export(trained, tmp_path / "m", parent=heads, plan=plan, inputs={}, val_before={}, val_after={})
    model = Predictor(tmp_path / "m")
    assert trained.state.extension["spec"]["view"].get("prior")
    assert np.allclose(model.predict_x(x[:15]), forward.predict(trained.state, x[:15]), rtol=0, atol=1e-12)
    assert np.allclose(model.predict_x(x[3:4])[0], forward.predict(trained.state, x[3:4])[0], rtol=0, atol=1e-12)


def test_keep_refit_takes_the_new_keys_and_row_weights_false_ignores_the_weights(absent):
    heads, cum, val, _, gone = absent
    kept, rec = _run(heads, cum, val, {"keep": True, "absent_shift": 1.0, "prior_power": 1.0})
    assert rec["selected_by"] == "parent's setting (keep)" and rec["absent_shift"]["Ethanol"]["moved"]
    assert kept.extension["spec"]["view"]["prior"] and kept.extension["spec"]["view"]["stage"] == heads.extension["spec"]["view"]["stage"]
    weight = np.where(cum.new, 10.0, 1.0)
    weight = weight / weight.mean()
    weighted, _ = _run(heads, cum, val, {"keep": True}, weight)
    equal, _ = _run(heads, cum, val, {"keep": True, "row_weights": False}, weight)
    unweighted, _ = _run(heads, cum, val, {"keep": True})
    f_w, f_e, f_u = (s.extension["fixed"] for s in (weighted, equal, unweighted))
    assert all(np.array_equal(f_e[k], f_u[k]) for k in f_u)
    assert not np.array_equal(f_w["view_full_mu"], f_u["view_full_mu"])


def test_first_stage_prior_comes_from_the_unseen_validation_objects(absent):
    heads, cum, val, _, _ = absent
    tr, va = rows("A", "train"), rows("A", "validation")
    op = {"prior_power": 0.25, "prior_power_first": 1.0}
    first, rec = addon_view.view_heads(parent("A"), tr, None, va, dict({"op": "view_heads"}, **op), {"parent": parent("A"), "train": tr})
    toluene = heads.meta["classes"].index("Toluene")
    assert rec["prior"]["source"] == "validation objects without training rows" and rec["prior"]["rows"] == len(va.y)
    assert rec["prior"]["power"] == 1.0 and rec["prior"]["factors"][toluene] < 0.05      # 5 of 1,244 against 74 of 445
    later, rec = _run(heads, cum, val, op)                                                 # stage 1: prior_power
    assert rec["prior"]["power"] == 0.25 and rec["prior"]["source"] == "stage 1"
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "prior_power_first": 5}, "classification")


def test_vanished_rule_walks_back_needs_enough_expected_rows_and_lets_go_on_return():
    n = 4
    y0 = np.repeat([0, 1, 2, 3], 30)                                        # stage 0: every class
    stage_rows = [np.repeat([0, 1, 2], 20) for _ in range(4)]               # stages 1-4 without class 3
    y = np.concatenate([y0] + stage_rows)
    gf = np.concatenate([np.zeros(120, np.int64)] + [np.full(60, s) for s in range(1, 5)])
    rule = dict(alpha=1.0, tau=0.05, expect=20.0, floor=0.0)

    def at(stage, parent_w=None, yy=y, gg=gf):                              # prior_vanish_later: masks after stage 0
        keep = gg <= stage
        return addon_view._vanished_prior(yy[keep], gg[keep], None, None, n, stage, np.zeros(0, np.intp),
                                          parent_w=parent_w, later=True, **rule)

    w1, info = at(1)                                                        # e = 60 * 31/184 = 10.1: too few
    assert w1 is None and info["classes"][3]["state"] == "present" and info["classes"][3]["e"] < 20
    w1p, info = at(1, parent_w=np.array([1.0, 1.0, 1.0, 0.0]))              # ... so the parent's factor stays
    assert info["classes"][3]["state"] == "kept" and list(w1p) == [1.0, 1.0, 1.0, 0.0]
    w4, info = at(4)                                                        # 240 * 31/364 = 20.4: enough
    c3 = info["classes"][3]
    assert c3["state"] == "vanished" and c3["stages"] == [4, 3, 2, 1] and c3["k"] == 0 and c3["e"] >= 20
    assert list(w4) == [1.0, 1.0, 1.0, 0.0] and all(info["classes"][c]["state"] == "released" for c in range(3))
    back = np.concatenate([y, np.repeat([0, 1, 2, 3], 8)])                  # stage 5: class 3 at scale again
    gb = np.concatenate([gf, np.full(32, 5)])
    w5, info = at(5, parent_w=w4, yy=back, gg=gb)
    assert w5 is None and info["classes"][3]["state"] == "released"
    soft, _ = addon_view._vanished_prior(y, gf, None, None, n, 4, np.zeros(0, np.intp), 1.0, 0.05, 20.0, 0.0, soft=1.0,
                                         later=True)
    assert 0 < soft[3] < 0.05 and list(soft[:3]) == [1.0, 1.0, 1.0]
    # Stage 0: the validation objects without a training row are the window.
    yv = np.concatenate([np.repeat([0, 1, 2], 100), [3]])
    w0, info = addon_view._vanished_prior(y0, np.zeros(120, np.int64), yv, np.zeros(301, np.int64), n, 0,
                                          np.arange(301), 1.0, 0.05, 20.0, 0.0)
    assert list(w0) == [1.0, 1.0, 1.0, 0.0] and info["classes"][3]["n"] == 301 and info["classes"][0]["state"] == "present"


def test_a_vanished_class_is_never_predicted_on_any_path(tmp_path):
    base = parent("A")
    tr, va = rows("A", "train"), rows("A", "validation")
    toluene = base.meta["classes"].index("Toluene")
    op = {"op": "view_heads", "prior_classes": "vanished"}
    state, rec = addon_view.view_heads(base, tr, None, va, op, {"parent": base, "train": tr})
    v = rec["prior"]["classes"]["Toluene"]
    assert v["state"] == "vanished" and v["k"] == 5 and v["n"] == len(va.y) and rec["prior"]["factors"][toluene] == 0.0
    assert all(c["state"] == "present" for name, c in rec["prior"]["classes"].items() if name != "Toluene")
    batch = forward.predict(state, va.x)
    single = np.concatenate([forward.predict(state, va.x[i:i + 1]) for i in range(0, len(va.y), 9)])
    assert np.all(batch[:, toluene] == 0.0) and np.all(single[:, toluene] == 0.0)
    assert np.allclose(single, batch[::9], rtol=0, atol=1e-11) and (batch.argmax(1) != toluene).all()
    plan = TrainPlan(tool="view_heads", params={}, epochs=1, post=[op])
    trained = train(base, tr, plan, val=va)
    export(trained, tmp_path / "m", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    model = Predictor(tmp_path / "m")
    assert np.allclose(model.predict_x(va.x[:30]), forward.predict(trained.state, va.x[:30]), rtol=0, atol=1e-12)
    assert all(model.predict_x(va.x[i:i + 1])[0].argmax() != toluene for i in range(0, 60, 7))
    # Nothing vanishes (expected rows never enough): the same arrays as without the keys, no prior stored.
    plain, _ = addon_view.view_heads(base, tr, None, va, {"op": "view_heads"}, {"parent": base, "train": tr})
    same, rec = addon_view.view_heads(base, tr, None, va, dict(op, prior_expect=10_000), {"parent": base, "train": tr})
    assert "view_prior" not in same.extension["fixed"] and rec["prior"]["why"] == "no class vanished"
    assert set(same.extension["fixed"]) == set(plain.extension["fixed"])
    assert all(np.array_equal(same.extension["fixed"][k], plain.extension["fixed"][k]) for k in plain.extension["fixed"])
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "prior_classes": "gone"}, "classification")
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "prior_ratio": 1.5}, "classification")


def test_by_default_masks_start_only_at_the_first_stage_and_later_rounds_keep_or_release_them():
    n = 4
    y = np.concatenate([np.repeat([0, 1, 2, 3], 30)] + [np.repeat([0, 1, 2], 20) for _ in range(4)])
    gf = np.concatenate([np.zeros(120, np.int64)] + [np.full(60, s) for s in range(1, 5)])
    args = (y, gf, None, None, n, 4, np.zeros(0, np.intp), 1.0, 0.05, 20.0, 0.0)
    assert addon_view._vanished_prior(*args, later=True)[0][3] == 0.0                       # later: masked at stage 4
    none, info = addon_view._vanished_prior(*args)                                          # default: no new mask
    assert none is None and info["classes"][3]["state"] == "present" and info["classes"][3]["e"] >= 20
    kept, info = addon_view._vanished_prior(*args, parent_w=np.array([1.0, 1.0, 1.0, 0.0]))
    assert list(kept) == [1.0, 1.0, 1.0, 0.0] and info["classes"][3]["state"] == "kept"      # the parent's mask holds
    back = np.concatenate([y, np.repeat([0, 1, 2, 3], 8)])
    gb = np.concatenate([gf, np.full(32, 5)])
    w5, info = addon_view._vanished_prior(back, gb, None, None, n, 5, np.zeros(0, np.intp), 1.0, 0.05, 20.0, 0.0,
                                          parent_w=np.array([1.0, 1.0, 1.0, 0.0]))
    assert w5 is None and info["classes"][3]["state"] == "released"                         # back at scale: let go
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "prior_vanish_later": "yes"}, "classification")


def test_head_new_weight_weighs_the_latest_stage_whatever_the_plan_weights(absent):
    heads, cum, val, _, _ = absent
    by_op, rec = _run(heads, cum, val, {"keep": True, "head_new_weight": 10.0}, weight=np.full(len(cum.y), 1.0))
    assert rec["head_weight"] == {"stage": 1, "multiple": 10.0, "rows": int(cum.new.sum())}
    w = np.where(cum.new, 10.0, 1.0)
    by_weight, _ = _run(heads, cum, val, {"keep": True}, weight=w / w.mean())
    assert all(np.allclose(by_op.extension["fixed"][k], by_weight.extension["fixed"][k], rtol=0, atol=1e-12)
               for k in by_weight.extension["fixed"])
    plain, rec0 = _run(heads, cum, val, {"keep": True, "head_new_weight": 0})
    assert "head_weight" not in rec0
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "head_new_weight": -1}, "classification")


def test_pair_new_tries_the_parents_worst_new_row_pair_and_keeps_the_better_value(absent):
    heads, cum, val, _, _ = absent
    first, rec1 = _run(heads, cum, val, {})
    both, rec = _run(heads, cum, val, {"pair_new": True})
    info = rec["pair_new"]
    assert info["new_rows"] == int(cum.new.sum() + val.new.sum()) and info["pair"] is not None
    if info.get("chosen") is None:                                     # same pair as the validation rows pick
        assert all(np.array_equal(both.extension["fixed"][k], first.extension["fixed"][k]) for k in first.extension["fixed"])
    else:
        forced, rec2 = _run(heads, cum, val, {"pair_force": info["pair"]})
        assert rec2["pair_tried"] == info["pair"] and info["value_new"] == rec2["value"] and info["value_first"] == rec1["value"]
        kept = rec2 if info["chosen"] == "new-row pair" else rec1
        assert rec["value"] == kept["value"] and kept["value"] == max(rec1["value"], rec2["value"]) or not kept["inside_old"]
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "pair_force": [2, 2]}, "classification")


def test_pair_new_never_takes_a_pass_that_stored_no_heads(absent, monkeypatch):
    heads, cum, val, _, _ = absent
    real = addon_view._view_heads
    calls = []

    def second_fails(state, fit, weight, val, op, context):
        out = real(state, fit, weight, val, op, context)
        calls.append(op.get("pair_force"))
        if op.get("pair_force"):                          # the forced pass ends as "no head setting" / limit exit
            rec = dict(out[1], applied=False, value=10.0, inside_old=True)
            return addon_view._strip(state), rec
        toluene = state.meta["classes"].index("Toluene")
        return out[0], dict(out[1], pair_tried=[0, toluene])   # a pair the new rows do not pick: forces a second pass
    monkeypatch.setattr(addon_view, "_view_heads", second_fails)
    first, rec = addon_view.view_heads(heads, cum, None, val, {"op": "view_heads", "pair_new": True,
                                                               "prior_classes": "vanished"}, {"parent": heads, "train": cum})
    assert len(calls) == 2 and calls[1] is not None, calls  # the second, forced pass ran ...
    assert rec["pair_new"]["chosen"] == "validation pair" and rec["applied"]   # ... and its higher value lost
    kept = first.extension["fixed"]                         # the first pass with its heads (and factors when it has any)
    assert "view_full_mu" in kept and bool(first.extension["spec"]["view"].get("prior")) == ("view_prior" in kept)

    def no_value(state, fit, weight, val, op, context):
        out = real(state, fit, weight, val, op, context)
        return out[0], dict(out[1], value=None)
    monkeypatch.setattr(addon_view, "_view_heads", no_value)
    state, rec = addon_view.view_heads(heads, cum, None, val, {"op": "view_heads", "pair_new": True},
                                       {"parent": heads, "train": cum})
    assert rec["value"] is None and "pair_new" not in rec and state is not None
