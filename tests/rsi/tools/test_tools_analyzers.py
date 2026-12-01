import numpy as np

from rsi.tools import analyzers as az

from tools_synth import HARD_PAIR, REGIME_COL, SKEW_COL, D


def test_confusable_pair_found(cls_ctx):
    info = az.most_confusable_pair(cls_ctx.parent, cls_ctx.train, cls_ctx.task)
    assert info is not None
    assert tuple(info["pair"]) == HARD_PAIR
    assert info["share"] > 0.6


def test_confusion_matrix_counts():
    cm = az.confusion_matrix(np.array([0, 0, 1, 2]), np.array([0, 1, 0, 2]), 3)
    assert cm.sum() == 4 and cm[0, 1] == 1 and cm[1, 0] == 1
    pairs = az.confusable_pairs(cm)
    assert pairs[0]["pair"] == (0, 1) and pairs[0]["errors"] == 2


def test_skewed_features_found(cls_ctx):
    cols = [c["column"] for c in az.skewed_features(cls_ctx.train.x)]
    assert cols == [SKEW_COL]


def test_skewed_none_on_gaussian():
    x = np.random.default_rng(0).normal(5, 1, size=(500, 6))
    assert az.skewed_features(x) == []


def test_regime_columns_found(cls_ctx, reg_ctx):
    for ds in (cls_ctx.train, reg_ctx.train):
        cols = az.regime_columns(ds.x)
        assert [c["column"] for c in cols] == [REGIME_COL]
        assert cols[0]["levels"] == 3


def test_regime_none_on_continuous():
    x = np.random.default_rng(0).normal(size=(400, 5))
    assert az.regime_columns(x) == []


def test_new_rows_and_novelty(cls_ctx):
    s = az.new_row_summary(cls_ctx.train)
    assert s["n_new"] == 24 and s["n_old"] == len(cls_ctx.train.y) - 24
    ds = cls_ctx.train
    x = ds.x.copy()
    x[ds.new, 2:] += 20.0
    sc = az.novelty_scores(x, ds.new)
    assert sc[ds.new].min() > sc[~ds.new].max() * 0.5 and np.median(sc[ds.new]) > 5 * np.median(sc[~ds.new])

    class _D: pass
    d = _D(); d.x, d.new = x, ds.new
    assert az.has_new_device(d)
    assert not az.has_new_device(ds)


def test_recency_and_class_distribution(cls_ctx):
    w = az.recency_weights(cls_ctx.train.group, 0.5)
    g = cls_ctx.train.group
    assert abs(w.mean() - 1) < 1e-9
    assert w[g == 2].mean() > w[g == 1].mean() > w[g == 0].mean()
    dist = az.class_distribution(cls_ctx.train.y, 4)
    assert abs(dist.sum() - 1) < 1e-9


def test_replay_mix_share():
    new = np.array([True] * 10 + [False] * 90)
    w = az.replay_mix_weights(new, 0.5)
    assert abs(w[new].sum() / w.sum() - 0.5) < 1e-9


def test_balanced_weights():
    y = np.array([0] * 90 + [1] * 10)
    w = az.balanced_class_weights(y, 2, 1.0)
    assert w[1] > w[0]
    assert abs((w * np.bincount(y)).sum() / 100 - 1) < 1e-9


def test_param_caps(cls_ctx):
    assert az.max_widen(cls_ctx.parent) == 128 - D
    d_in, d_out = D, 4
    assert 0 < az.max_branch_hidden(cls_ctx.parent, d_in, d_out) <= 64


def test_extension_param_count_matches_core():
    from pathlib import Path
    from rsi.core import BranchSpec, load_model, load_rows, task_info
    from rsi.core.checkpoint import extension_parameter_count
    from rsi.core.weights import add_branch, add_calibration
    root = Path(__file__).resolve().parents[3] / "data" / "raw" / "official_1_0_4" / "B"  # regression package
    parent = load_model(root)
    train = load_rows(root / "public" / "train.jsonl", task_info({}, parent.meta), "train")
    assert az.extension_param_count(None) == 0 and az.extension_param_count(parent.extension) == 0
    branched = add_branch(parent, BranchSpec(hidden=3), train)
    n_branch = az.extension_param_count(branched.extension)
    assert n_branch == extension_parameter_count(branched.extension) > 0
    calibrated = add_calibration(branched, train)
    assert az.extension_param_count(calibrated.extension) == extension_parameter_count(calibrated.extension) > n_branch
