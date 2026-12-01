"""View heads (rsi.core.addon_view): identity at zero, export round trip, the official A path, arrivals, and the
sheets a setting is measured on (validation rows, trend, gain, forward replay)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from core_helpers import parent, rows, take
from rsi.core import forward, train
from rsi.core import addon_view
from rsi.core.checkpoint import clone_state, finalize_extension_spec, validate_state
from rsi.core.exporting import export
from rsi.core.metrics import classification_metrics
from rsi.core.predictor import Predictor
from rsi.core.types import TrainPlan
from rsi.core.weights import _empty_extension

POST = [{"op": "view_heads"}]


@pytest.fixture(scope="module")
def stage1():
    base = parent("A")
    tr, va = rows("A", "train"), rows("A", "validation")
    plan = TrainPlan(tool="view_heads", params={}, epochs=5, post=POST)
    return base, tr, va, plan, train(base, tr, plan, val=va)


def _network_proba(state, x):
    out = forward.model_output(state, x)
    out = out - out.max(axis=1, keepdims=True)
    e = np.exp(out)
    return e / e.sum(axis=1, keepdims=True)


def test_zero_coefficients_return_the_network_bit_for_bit(stage1):
    _, _, va, _, trained = stage1
    state = clone_state(trained.state)
    state.extension["spec"]["view"] = dict(state.extension["spec"]["view"], c_full=0.0, share=0.0)
    validate_state(state)
    p = _network_proba(state, va.x)
    assert np.array_equal(forward.predict(state, va.x), p)
    assert addon_view.apply(state.extension, va.x, p) is p


def test_pair_head_leaves_ungated_rows_unchanged(stage1):
    _, _, va, _, trained = stage1
    state = clone_state(trained.state)
    spec = state.extension["spec"]["view"]
    state.extension["spec"]["view"] = dict(spec, c_full=0.0)
    p = _network_proba(state, va.x)
    q = forward.predict(state, va.x)
    a, b = spec["pair"]
    outside = ~np.isin(p.argmax(1), [a, b])
    assert outside.any() and np.array_equal(q[outside], p[outside])
    assert np.allclose(q.sum(1), 1.0)


def test_official_a_batch1_to_batch2(stage1):
    _, _, va, _, trained = stage1
    record = [h for h in trained.history if h.get("post") == "view_heads"][0]
    assert record["applied"] and record["block_length"] == 8
    f1 = classification_metrics(forward.predict(trained.state, va.x), va.y)["macro_f1"]
    assert f1 > 0.89, f1
    plain = classification_metrics(_network_proba(trained.state, va.x), va.y)["macro_f1"]
    assert plain < 0.75
    # The second batch never enters training, so the shift towards it is measured (five classes with rows on both
    # sides) and continued; the setting with the best validation reading alone mixes blocks with each other and
    # falls on both stressed sheets, the chosen one stays inside the blocks.
    assert record["selected_by"] == "mean over clean, gain, trend"
    assert record["stress"]["trend"]["classes"] == 5 and record["stress"]["trend"]["cut"] == 0
    assert record["full_view"] == "slog" and record["pair"] == ["Ethanol", "Acetaldehyde"]
    alone, chosen = record["validation_alone"], record["scores"]
    assert alone["full_view"] == "slog+cross" and alone["scores"]["clean"] > chosen["clean"]
    assert chosen["trend"] > alone["scores"]["trend"] + 0.1 and chosen["gain"] > alone["scores"]["gain"] + 0.1
    assert trained.state.extension["spec"]["view"]["stage"] == 0
    total = trained.state.meta["parameter_count"] + sum(v.size for v in trained.state.extension["fixed"].values())
    assert total < 100_000
    assert all(k.startswith("view_") and v.dtype == np.float64 for k, v in trained.state.extension["fixed"].items())
    json.dumps(trained.state.extension["spec"]["view"])


def test_export_round_trip_single_row_equals_batch(stage1, tmp_path):
    base, _, va, plan, trained = stage1
    export(trained, tmp_path / "m", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    model = Predictor(tmp_path / "m")
    batch = model.predict_x(va.x[:50])
    assert np.allclose(batch, forward.predict(trained.state, va.x[:50]), rtol=0, atol=1e-12)
    for i in range(0, 50, 7):
        assert np.allclose(model.predict_x(va.x[i:i + 1])[0], batch[i], rtol=0, atol=1e-12)


def test_arrival_refits_on_a_parent_with_heads(stage1, tmp_path):
    base, tr, va, plan, trained = stage1
    rng = np.random.default_rng(0)
    half = np.sort(rng.permutation(len(va.y))[: len(va.y) // 2])
    arrived = take(va, half)
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, arrived.x]), np.concatenate([tr.y, arrived.y])
    cum.ids, cum.new = tr.ids + arrived.ids, np.concatenate([tr.new, np.ones(len(half), bool)])
    cum.group = np.concatenate([tr.group, np.ones(len(half), np.int64)])
    again = train(trained.state, cum, plan, val=va)
    record = [h for h in again.history if h.get("post") == "view_heads"][0]
    assert record["applied"], record
    old, new = trained.state.extension["fixed"], again.state.extension["fixed"]
    assert not np.array_equal(old["view_scale"], new["view_scale"])        # statistics refitted on the new rows
    export(again, tmp_path / "m2", parent=trained.state, plan=plan, inputs={}, val_before={}, val_after={})
    p = Predictor(tmp_path / "m2").predict_x(va.x[:20])
    assert np.allclose(p, forward.predict(again.state, va.x[:20]), rtol=0, atol=1e-12)


def test_a_later_stage_is_replayed_and_the_setting_stays_between_arrivals(stage1):
    base, tr, va, plan, trained = stage1
    order = np.random.default_rng(0).permutation(len(va.y))
    to_train, to_val, rest = np.sort(order[:300]), np.sort(order[300:420]), np.sort(order[300:])
    part = take(va, to_train)
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, part.x]), np.concatenate([tr.y, part.y])
    cum.ids = tr.ids + part.ids
    cum.new = np.concatenate([np.zeros(len(tr.y), bool), np.ones(len(part.y), bool)])
    cum.group = cum.new.astype(np.int64)
    val = take(va, rest)
    val.new = np.isin(rest, to_val)
    val.group = val.new.astype(np.int64)
    again = train(trained.state, cum, plan, val=val)
    record = [h for h in again.history if h.get("post") == "view_heads"][0]
    assert record["applied"], record
    assert record["stress"]["forward"] == {"stages": [1], "rows": 120}       # heads from the first batch alone
    assert record["stress"]["trend"]["cut"] == 1 and set(record["scores"]) == {"clean", "forward", "gain", "trend"}
    assert record["stress"]["trend"]["stage_gap"] == 1.0                       # older rows one stage behind
    spec = again.state.extension["spec"]["view"]
    assert spec["stage"] == 1
    third = train(again.state, cum, plan, val=val)                            # no arrival in between
    kept = [h for h in third.history if h.get("post") == "view_heads"][0]
    assert kept["selected_by"] == "parent's setting" and kept["grid"] == 1 and "stress" not in kept
    names = ("pair", "pair_views", "full_view", "shrink", "pair_shrink", "c_full", "share", "stage")
    assert {k: third.state.extension["spec"]["view"][k] for k in names} == {k: spec[k] for k in names}
    assert not np.array_equal(third.state.trunk["w1"], again.state.trunk["w1"])     # the network did train on
    reopened = train(again.state, cum, TrainPlan(tool="view_heads", params={}, epochs=5,
                                                 post=[{"op": "view_heads", "reselect": True}]), val=val)
    assert [h for h in reopened.history if h.get("post") == "view_heads"][0]["grid"] > 1


def test_an_arrival_changes_the_setting_only_for_a_clear_gain(stage1):
    """The parent's setting is measured with all others; with a margin above every possible gain it stays, and the
    rows of earlier stages may not carry more errors than the cap allows."""
    base, tr, va, plan, trained = stage1
    order = np.random.default_rng(1).permutation(len(va.y))
    to_train, rest = np.sort(order[:200]), np.sort(order[200:])
    part = take(va, to_train)
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, part.x]), np.concatenate([tr.y, part.y])
    cum.ids = tr.ids + part.ids
    cum.new = np.concatenate([np.zeros(len(tr.y), bool), np.ones(len(part.y), bool)])
    cum.group = cum.new.astype(np.int64)
    val = take(va, rest)
    val.new = np.arange(len(rest)) < 100
    val.group = val.new.astype(np.int64)
    spec = trained.state.extension["spec"]["view"]
    names = ("pair", "pair_views", "full_view", "shrink", "pair_shrink", "c_full", "share")

    def run(**op):
        out = train(trained.state, cum, TrainPlan(tool="view_heads", params={}, epochs=5,
                                                  post=[dict({"op": "view_heads"}, **op)]), val=val)
        return out.state.extension["spec"]["view"], [h for h in out.history if h.get("post") == "view_heads"][0]

    held, record = run(switch_margin=1.0)
    assert {k: held[k] for k in names} == {k: spec[k] for k in names} and held["stage"] == 1
    assert record["switch"]["kept"] and record["switch"]["best_value"] >= record["switch"]["parent_setting_value"]
    free, record = run(switch_margin=0.0)
    assert "switch" not in record and record["scores"]["clean"] > 0.9
    old = record["old_rows"]
    assert old["rows"] == len(rest) - 100 and old["errors"] <= old["allowed"] == 2.0 * old["parent_errors"]
    strict, record = run(switch_margin=0.0, old_cap=0.0)
    assert record["old_rows"]["allowed"] == 0.0 and record["old_rows"]["settings_over"] > 0
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "switch_margin": 2}, "classification")


def test_trend_step_is_one_stage_whatever_the_length_of_the_history(stage1):
    """Three arrival stages: the shift from the older rows to the newest stage is divided by the mean distance in
    stages before it is continued, and every later stage is replayed with the heads of the rows before it."""
    base, tr, va, plan, trained = stage1
    order = np.random.default_rng(4).permutation(len(va.y))
    chunks = [np.sort(order[i * 300:(i + 1) * 300]) for i in range(3)]
    rest = np.sort(order[900:])
    cum = take(tr, np.arange(len(tr.y)))
    group = [np.zeros(len(tr.y), np.int64)]
    for stage, chunk in enumerate(chunks, start=1):
        part = take(va, chunk[:240])
        cum.x, cum.y = np.concatenate([cum.x, part.x]), np.concatenate([cum.y, part.y])
        cum.ids = cum.ids + part.ids
        group.append(np.full(240, stage, np.int64))
    cum.group = np.concatenate(group)
    cum.new = cum.group == 3
    held = np.concatenate([rest] + [chunk[240:] for chunk in chunks])
    val = take(va, held)
    val.group = np.concatenate([np.zeros(len(rest), np.int64)] + [np.full(60, stage, np.int64) for stage in (1, 2, 3)])
    val.new = val.group == 3
    again = train(trained.state, cum, plan, val=val)
    record = [h for h in again.history if h.get("post") == "view_heads"][0]
    trend, replay = record["stress"]["trend"], record["stress"]["forward"]
    older = cum.group[cum.group < 3]
    assert trend["cut"] == 3 and trend["stage_gap"] == pytest.approx(3 - older.mean(), abs=1e-3) and trend["stage_gap"] > 2
    assert replay == {"stages": [1, 2, 3], "rows": 180}
    assert again.state.extension["spec"]["view"]["stage"] == 3


def test_selection_loop_gives_the_classes_of_fuse():
    rng = np.random.default_rng(5)
    n, c = 300, 6
    for _ in range(40):
        p = rng.dirichlet(np.ones(c) * rng.choice([0.2, 1.0, 4.0]), size=n)
        q = rng.dirichlet(np.ones(c), size=n)
        odds = rng.normal(0, 3, size=n)
        a, b = sorted(rng.choice(c, size=2, replace=False).tolist())
        cf, share = float(rng.choice([0.0, 0.25, 0.75])), float(rng.choice([0.4, 0.9]))
        want = addon_view.fuse(p, np.log(q), cf, (a, b), odds, share).argmax(1)
        out = (1 - cf) * p + cf * q if cf else p
        top = out.argmax(1)
        got = addon_view._pair_hat(top, *addon_view._gate_rows(out, top, (a, b)), (a, b), addon_view._sigmoid(odds), share)
        assert np.array_equal(got, want)
        assert (got != top).any() or share == 0


def test_measured_shift_needs_two_classes_with_rows_on_both_sides():
    rng = np.random.default_rng(2)
    xa, xb = np.exp(rng.normal(0, 0.1, size=(60, 4))), np.exp(rng.normal(0, 0.1, size=(60, 4)) + [0.5, 0.0, -0.3, 0.0])
    ya, yb = np.repeat([0, 1, 2], 20), np.repeat([0, 1, 2], 20)
    shift, used = addon_view._log_shift(xa, ya, xb, yb, 3, 1e-6)
    assert used == 3 and np.allclose(shift, [0.5, 0.0, -0.3, 0.0], atol=0.08)
    yb_one = np.where(np.arange(60) < 55, 0, 1)                              # one class left with enough rows
    assert addon_view._log_shift(xa, ya, xb, yb_one, 3, 1e-6) == (None, 1)


def test_degrades_without_block_structure_or_rows():
    base = parent("A")
    tr, va = rows("A", "train"), rows("A", "validation", limit=300)
    plan = TrainPlan(tool="view_heads", params={}, epochs=1, post=POST)
    perm = np.random.default_rng(1).permutation(tr.x.shape[1])
    state, record = addon_view.view_heads(base, take(tr, np.arange(10)), None, va, {"op": "view_heads"},
                                          {"parent": base, "train": tr})
    assert state is base and not record["applied"] and "training rows" in record["why"]
    shuffled = take(tr, np.arange(len(tr.y)))
    shuffled.x = tr.x[:, perm]
    assert addon_view.detect_blocks(shuffled.x) is None
    state, record = addon_view.view_heads(base, shuffled, None, va, {"op": "view_heads"}, {"parent": base, "train": tr})
    assert any("no block structure" in n for n in record.get("notes", [])) or "why" in record
    assert state.extension is None or state.extension["spec"].get("view", {}).get("L") == 1
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads"}, "regression")
    assert train(base, tr, plan, val=None).state is not None              # no validation, no earlier choice


def test_empty_extension_with_view_is_valid():
    base = parent("A")
    state = clone_state(base)
    state.extension = _empty_extension(state.meta)
    state.extension["spec"]["view"] = {"L": 8, "pair": None, "pair_views": ["cross"], "full_view": "slog",
                                       "shrink": 0.2, "c_full": 0.0, "share": 0.0, "gate": True}
    finalize_extension_spec(state.extension)
    validate_state(state)
    x = rows("A", "validation", limit=20).x
    assert np.array_equal(forward.predict(state, x), forward.predict(base, x))


def test_single_row_path_equals_the_batch_path_for_every_view_combination(stage1):
    """The prediction process reads one sample at a time: the folded single-row arithmetic gives the batch result."""
    _, tr, va, _, trained = stage1
    state = clone_state(trained.state)
    spec, fixed = state.extension["spec"]["view"], state.extension["fixed"]
    L, n_classes = int(spec["L"]), len(state.meta["classes"])
    fx = addon_view.view_fixed(tr.x, L)
    y = np.asarray(tr.y, dtype=int)
    pair = [int(c) for c in spec["pair"]] if spec.get("pair") else [0, 1]
    rows_pair = np.isin(y, pair)
    x = va.x[:120]
    proba = forward.predict(_without_heads(state), x)
    for full_view in addon_view.FULL_VIEWS:
        for pair_views in addon_view.PAIR_VIEWS:
            for c_full, share, gate in ((0.5, 0.6, True), (0.25, 0.0, True), (0.0, 0.9, False)):
                ext = {"spec": {"view": dict(spec, full_view=full_view, pair_views=list(pair_views), pair=pair,
                                             c_full=c_full, share=share, gate=gate)},
                       "fixed": dict(fixed, view_scale=fx["scale"], view_floor=fx["floor"])}
                head = addon_view.fit_lda(addon_view.make_view(tr.x, full_view, fx), y, n_classes)
                ext["fixed"].update({f"view_full_{k}": v for k, v in head.items()})
                for j, view in enumerate(pair_views):
                    two = addon_view.fit_lda(addon_view.make_view(tr.x[rows_pair], view, fx),
                                             (y[rows_pair] == pair[1]).astype(int), 2)
                    ext["fixed"].update({f"view_pair_{j}_{k}": v for k, v in two.items()})
                batch = addon_view.apply(ext, x, proba)
                single = np.concatenate([addon_view.apply(ext, x[i:i + 1], proba[i:i + 1]) for i in range(len(x))])
                assert np.allclose(single, batch, rtol=0, atol=1e-11), (full_view, pair_views, c_full, share)
                assert np.array_equal(single.argmax(1), batch.argmax(1))


def _without_heads(state):
    plain = clone_state(state)
    plain.extension["spec"]["view"] = dict(plain.extension["spec"]["view"], c_full=0.0, share=0.0)
    return plain


def test_keep_refits_the_parents_setting_across_an_arrival(stage1):
    """keep: the parent's setting is refitted on the new training rows even at an arrival, nothing is chosen or
    stressed, and the stored stage stays the parent's so that a later view_heads candidate still chooses."""
    base, tr, va, plan, trained = stage1
    order = np.random.default_rng(3).permutation(len(va.y))
    to_train, rest = np.sort(order[:300]), np.sort(order[300:])
    part = take(va, to_train)
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, part.x]), np.concatenate([tr.y, part.y])
    cum.ids = tr.ids + part.ids
    cum.new = np.concatenate([np.zeros(len(tr.y), bool), np.ones(len(part.y), bool)])
    cum.group = cum.new.astype(np.int64)
    val = take(va, rest)
    val.new = np.ones(len(rest), bool)
    val.group = np.ones(len(rest), np.int64)
    spec = trained.state.extension["spec"]["view"]
    keep = TrainPlan(tool="plain", params={}, epochs=2, post=[{"op": "view_heads", "keep": True}])
    out = train(trained.state, cum, keep, val=val)
    record = [h for h in out.history if h.get("post") == "view_heads"][0]
    assert record["applied"] and record["selected_by"] == "parent's setting (keep)" and record["grid"] == 1
    assert "stress" not in record and "old_rows" not in record and "switch" not in record
    names = ("pair", "pair_views", "full_view", "shrink", "pair_shrink", "c_full", "share", "stage")
    got = out.state.extension["spec"]["view"]
    assert {k: got[k] for k in names} == {k: spec[k] for k in names} and got["stage"] == 0
    old, new = trained.state.extension["fixed"], out.state.extension["fixed"]
    assert set(old) == set(new) and not np.array_equal(old["view_full_mu"], new["view_full_mu"])
    # The arrays are the LDA of the training rows under the parent's setting: the network does not enter the fit.
    fx = addon_view.view_fixed(cum.x, int(spec["L"]))
    head = addon_view.fit_lda(addon_view.make_view(cum.x, spec["full_view"], fx), cum.y, len(trained.state.meta["classes"]),
                              spec["shrink"])
    assert all(np.array_equal(new[f"view_full_{k}"], head[k]) for k in addon_view.HEAD_KEYS)
    # Without keep the same arrival chooses afresh (four sheets) and stores the new stage.
    free = train(trained.state, cum, plan, val=val)
    chose = [h for h in free.history if h.get("post") == "view_heads"][0]
    assert chose["grid"] > 1 and free.state.extension["spec"]["view"]["stage"] == 1
    # Within a stage keep and the ordinary refit are the same operation, bit for bit.
    same = train(free.state, cum, keep, val=val)
    usual = train(free.state, cum, TrainPlan(tool="plain", params={}, epochs=2, post=POST), val=val)
    a, b = same.state.extension, usual.state.extension
    assert a["spec"]["view"] == b["spec"]["view"]
    assert all(np.array_equal(a["fixed"][k], b["fixed"][k]) for k in a["fixed"])


def test_keep_without_parent_heads_changes_nothing():
    base = parent("A")
    tr, va = rows("A", "train", limit=400), rows("A", "validation", limit=200)
    state, record = addon_view.view_heads(base, tr, None, va, {"op": "view_heads", "keep": True},
                                          {"parent": base, "train": tr})
    assert state is base and not record["applied"] and "no heads" in record["why"]
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "keep": "yes"}, "classification")


def test_forward_unseen_replays_only_stages_with_new_training_rows(stage1):
    """forward "unseen": a stage is replayed only when all its training rows are new this round (the parent's
    network has not trained on them); once they are old the forward sheet is left out."""
    base, tr, va, plan, trained = stage1
    order = np.random.default_rng(0).permutation(len(va.y))
    to_train, to_val, rest = np.sort(order[:300]), np.sort(order[300:420]), np.sort(order[300:])
    part = take(va, to_train)
    cum = take(tr, np.arange(len(tr.y)))
    cum.x, cum.y = np.concatenate([tr.x, part.x]), np.concatenate([tr.y, part.y])
    cum.ids = tr.ids + part.ids
    cum.new = np.concatenate([np.zeros(len(tr.y), bool), np.ones(len(part.y), bool)])
    cum.group = cum.new.astype(np.int64)
    val = take(va, rest)
    val.new = np.isin(rest, to_val)
    val.group = val.new.astype(np.int64)
    unseen = TrainPlan(tool="view_heads", params={}, epochs=5, post=[{"op": "view_heads", "forward": "unseen"}])
    record = [h for h in train(trained.state, cum, unseen, val=val).history if h.get("post") == "view_heads"][0]
    assert record["stress"]["forward"] == {"stages": [1], "rows": 120, "scope": "unseen"}
    cum.new = np.zeros(len(cum.y), bool)                                    # the stage-1 rows are old now
    record = [h for h in train(trained.state, cum, unseen, val=val).history if h.get("post") == "view_heads"][0]
    assert "forward" not in record["stress"] and set(record["scores"]) == {"clean", "gain", "trend"}
    with pytest.raises(ValueError):
        addon_view._check({"op": "view_heads", "forward": "latest"}, "classification")
