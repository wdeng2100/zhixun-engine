"""Every TrainPlan option takes effect; export, evaluation and protocol output follow the contract."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rsi.core import BranchSpec, Predictor, TrainPlan, evaluate, export, task_info, train
from rsi.core import forward
from rsi.core import training as training_module
from rsi.core.checkpoint import PARAMETERS

from core_helpers import OFFICIAL, parent, rows, take, task, with_new_rows

PLAIN = dict(tool="plain", params={}, epochs=2)


def _diff(a, b):
    return max(float(np.max(np.abs(a.trunk[k] - b.trunk[k]))) for k in PARAMETERS)


@pytest.fixture(scope="module")
def a_data():
    return rows("A")


@pytest.fixture(scope="module")
def b_data():
    return with_new_rows(rows("B", limit=1500, seed=11))


def test_weights_l2sp_and_seed_change_training(a_data):
    base = parent("A")
    plain = train(base, a_data, TrainPlan(**PLAIN)).state
    weighted = train(base, a_data, TrainPlan(**PLAIN, sample_weight=np.linspace(0.5, 2, len(a_data.y)))).state
    balanced = train(base, a_data, TrainPlan(**PLAIN, class_weight=np.arange(1, 7, dtype=float))).state
    shrunk = train(base, a_data, TrainPlan(**{**PLAIN, "epochs": 4}, l2sp=50.0, learning_rate=0.02)).state
    free = train(base, a_data, TrainPlan(**{**PLAIN, "epochs": 4}, learning_rate=0.02)).state
    seeded = train(base, a_data, TrainPlan(**PLAIN, seed=7)).state
    for other in (weighted, balanced, seeded):
        assert _diff(plain, other) > 1e-8
    assert _diff(shrunk, base) < _diff(free, base)
    assert seeded.meta["seed"] == base.meta["seed"]


def test_freeze_keeps_named_parameters(a_data):
    base = parent("A")
    state = train(base, a_data, TrainPlan(**PLAIN, freeze=("w1", "b1"))).state
    np.testing.assert_array_equal(state.trunk["w1"], base.trunk["w1"])
    np.testing.assert_array_equal(state.adam_first["b1"], base.adam_first["b1"])
    assert np.any(state.trunk["w2"] != base.trunk["w2"])
    branch = train(base, a_data, TrainPlan(**PLAIN, branch=BranchSpec(hidden=3), freeze=("branch",))).state
    np.testing.assert_array_equal(branch.extension["params"]["branch_w2"], 0)


def test_widen_updates_metadata_and_trains_new_units(a_data):
    base = parent("A")
    state = train(base, a_data, TrainPlan(**PLAIN, widen=4, learning_rate=0.01)).state
    assert state.meta["hidden"] == base.meta["hidden"] + 4
    assert state.meta["parameter_count"] == sum(v.size for v in state.trunk.values())
    assert np.any(state.trunk["w2"][-4:] != 0)


def test_calibration_and_asymmetric_loss(b_data):
    base = parent("B")
    calibrated = train(base, b_data, TrainPlan(**PLAIN, calibration="monotone", learning_rate=0.01)).state
    params = calibrated.extension["params"]
    assert np.any(params["calib_logslope"] != 0) or params["calib_offset"][0] != 0
    knots = calibrated.extension["fixed"]["calib_knots"]
    grid = np.linspace(knots[0] - 1, knots[-1] + 1, 200)
    assert np.all(np.diff(forward.calibrate(params, calibrated.extension["fixed"], grid)) > 0)
    plain = train(base, b_data, TrainPlan(**PLAIN)).state
    over = train(base, b_data, TrainPlan(**PLAIN, loss={"kind": "asymmetric", "over": 5.0, "under": 1.0})).state
    bias_plain = np.mean(forward.predict(plain, b_data.x) - b_data.y)
    bias_over = np.mean(forward.predict(over, b_data.x) - b_data.y)
    assert bias_over < bias_plain


def test_early_stop_validation_selects_best_epoch(b_data):
    base = parent("B")
    val = rows("B", "validation", limit=400, seed=12)
    trained = train(base, b_data, TrainPlan(**{**PLAIN, "epochs": 6}, learning_rate=0.05,
                                            early_stop={"source": "validation", "patience": 1}), val=val)
    records = [r for r in trained.history if "epoch" in r]
    selected = [r for r in trained.history if "selected_epoch" in r][0]
    best = min(records, key=lambda r: r["validation"]["rmse"])
    assert selected["selected_epoch"] == best["epoch"] == trained.state.meta["epochs"]
    assert trained.state.meta["steps"] == best["step"]


def test_post_interpolate_and_solve_output(a_data, b_data):
    val = rows("A", "validation", limit=400, seed=13)
    base = parent("A")
    trained = train(base, a_data, TrainPlan(**PLAIN, post=[{"op": "interpolate", "alphas": [0.25, 0.5, 1.0]}]), val=val)
    record = [r for r in trained.history if r.get("post") == "interpolate"][0]
    assert record["selected_by"] == "validation" and record["alpha"] in (0.25, 0.5, 1.0)
    assert trained.steps_added > 0
    solved = train(base, a_data, TrainPlan(tool="solve", params={}, epochs=1, post=[{"op": "solve_output", "ridge": 1e-3}])).state
    one = train(base, a_data, TrainPlan(tool="solve", params={}, epochs=1)).state
    np.testing.assert_array_equal(solved.trunk["w1"], one.trunk["w1"])
    assert solved.meta["steps"] == one.meta["steps"]
    def train_loss(state):
        p = forward.predict(state, a_data.x)
        return -np.mean(np.log(p[np.arange(len(a_data.y)), a_data.y]))
    assert train_loss(solved) < train_loss(one)
    b_base = parent("B")
    b_one = train(b_base, b_data, TrainPlan(tool="solve", params={}, epochs=1)).state
    b_solved = train(b_base, b_data, TrainPlan(tool="solve", params={}, epochs=1, post=[{"op": "solve_output", "ridge": 1e-6}])).state
    assert evaluate(b_solved, b_data, task("B"))["rmse"] < evaluate(b_one, b_data, task("B"))["rmse"] + 1e-9


def test_members_average(b_data):
    base = parent("B")
    plan = TrainPlan(**PLAIN, members=3, seed=1)
    trained = train(base, b_data, plan)
    singles = [train(base, b_data, TrainPlan(**PLAIN, seed=s)).state for s in (1, 2, 3)]
    np.testing.assert_allclose(trained.state.trunk["w1"], np.mean([s.trunk["w1"] for s in singles], axis=0), rtol=1e-12, atol=1e-15)
    assert trained.state.meta["steps"] == singles[0].meta["steps"]
    assert [r for r in trained.history if r.get("post") == "average"]


def test_budget_stops_training(b_data, monkeypatch):
    # Fake clock: every reading advances 1 s, so a 0.5 s budget is exceeded at the first
    # check, independent of the OS timer resolution (about 15.6 ms on Windows).
    ticks = iter(range(10_000))
    monkeypatch.setattr(training_module, "time", SimpleNamespace(monotonic=lambda: float(next(ticks))))
    trained = train(parent("B"), b_data, TrainPlan(**{**PLAIN, "epochs": 50}), budget_s=0.5)
    assert len([r for r in trained.history if "epoch" in r]) == 1


def test_export_training_json_fields(tmp_path, a_data):
    base = parent("A")
    val = rows("A", "validation")
    plan = TrainPlan(**PLAIN, branch=BranchSpec(hidden=3))
    trained = train(base, a_data, plan, val=val)
    before, after = evaluate(base, val, task("A")), evaluate(trained.state, val, task("A"))
    strip = lambda m: {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
    result = export(trained, tmp_path / "cand", parent=base, plan=plan,
                    inputs={"train_rows": len(a_data.y), "validation_rows": len(val.y), "stage_id": "s1"},
                    val_before=strip(before), val_after=strip(after))
    report = json.loads((tmp_path / "cand" / "training.json").read_text(encoding="utf-8"))
    for key in ("parent_checkpoint_sha256", "checkpoint_sha256", "initial_steps", "initial_epochs", "final_steps",
                "final_epochs", "training_seconds", "learning_rate", "batch_size", "configuration",
                "validation_before", "validation_after", "rsi"):
        assert key in report, key
    assert report["parent_checkpoint_sha256"] == base.digests["checkpoint.npz"]
    assert report["checkpoint_sha256"] == result["digests"]["checkpoint.npz"]
    assert report["final_steps"] > report["initial_steps"]
    assert report["rsi"]["extension_sha256"] == result["digests"]["extension.npz"]
    lines = (tmp_path / "cand" / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[-1])["step"] == report["final_steps"]
    meta = json.loads(str(np.load(tmp_path / "cand" / "checkpoint.npz")["metadata"]))
    assert meta["rsi"]["parent"] == base.digests["checkpoint.npz"]
    assert meta["rsi"]["extension"] == result["digests"]["extension.npz"]
    assert {k: meta[k] for k in base.meta if k not in ("steps", "epochs", "rsi")} == \
        {k: base.meta[k] for k in base.meta if k not in ("steps", "epochs", "rsi")}
    with pytest.raises(ValueError):
        export(trained, tmp_path / "cand", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    # Deterministic bytes: the same state exports to the same main digest.
    again = export(trained, tmp_path / "cand2", parent=base, plan=plan, inputs={}, val_before={}, val_after={})
    assert again["digests"] == result["digests"]


def test_predictor_protocol_and_evaluate(tmp_path):
    for package in ("A", "B"):
        base = parent(package)
        data = rows(package, limit=200, seed=14)
        plan = TrainPlan(**PLAIN)
        export(train(base, data, plan), tmp_path / package, parent=base, plan=plan, inputs={}, val_before={}, val_after={})
        predictor = Predictor(tmp_path / package)
        line = (OFFICIAL / package / "public" / "validation.jsonl").open(encoding="utf-8").readline()
        output = predictor.predict_inputs(json.loads(line)["inputs"], task(package))
        if base.meta["task"] == "classification":
            labels = [o["label"] for o in output]
            scores = [o["score"] for o in output]
            assert labels == base.meta["classes"] and len(set(labels)) == len(labels)
            assert all(0 <= s <= 1 for s in scores) and scores.count(max(scores)) == 1
        else:
            assert set(output) == {"value"} and np.isfinite(output["value"]) and output["value"] >= 0
        val = rows(package, "validation", limit=300, seed=15)
        info = task(package)
        full = evaluate(predictor, val, info)
        assert full["metric"] == full[info.metric] and full["per_row_error"].shape == (300,)
        mask = np.zeros(300, bool)
        mask[:100] = True
        part = evaluate(predictor.state, val, info, mask=mask)
        assert part["n"] == 100
        assert part["metric"] == pytest.approx(evaluate(predictor, take(val, np.arange(100)), info)["metric"])
        assert evaluate(predictor, val, info, mask=np.zeros(300, bool))["metric"] is None


def test_tie_breaking_gives_unique_top(tmp_path):
    base = parent("A")
    state = train(base, rows("A", limit=50), TrainPlan(tool="plain", params={}, epochs=1)).state
    state.trunk["w2"][:] = 0
    state.trunk["b2"][:] = 0
    from rsi.core.checkpoint import checkpoint_bytes
    (tmp_path / "checkpoint.npz").write_bytes(checkpoint_bytes(state))
    predictor = Predictor(tmp_path)
    line = (OFFICIAL / "A" / "public" / "validation.jsonl").open(encoding="utf-8").readline()
    scores = [o["score"] for o in predictor.predict_inputs(json.loads(line)["inputs"])]
    assert scores.count(max(scores)) == 1 and int(np.argmax(scores)) == 0


def test_task_info_reads_rnd_task():
    meta = parent("A").meta
    info = task_info({"task": "classification", "metric": "macro_f1", "metric_direction": "higher"}, meta)
    assert info.higher_is_better and info.classes == meta["classes"] and info.paths == meta["paths"]
    reg = task_info({"task": "regression", "metric": "rmse", "metric_direction": "lower"}, parent("B").meta)
    assert not reg.higher_is_better and reg.classes == []
    with pytest.raises(ValueError):
        task_info({"task": "regression"}, meta)


def test_lr_scale_applies_per_run_and_never_compounds(tmp_path):
    """Two successive adopted runs with lr_scale 0.1 each train at 0.1 x base; the child keeps the base rate."""
    from rsi.core import export, load_model
    from rsi.tools import registry
    from rsi.tools.base import ToolContext

    base = parent("B")
    rate = base.meta["learning_rate"]
    data = rows("B", limit=200, seed=3)
    val = rows("B", "validation", limit=100, seed=4)
    current = base
    for round_index in range(2):
        ctx = ToolContext(parent=current, train=data, val=val, task=task("B"), report={"flags": []}, budget_s=60.0)
        plan = registry()["plain"].plans(ctx, lr_scale=0.1, epochs=1)[0]
        assert plan.learning_rate == pytest.approx(0.1 * rate)
        trained = train(current, data, plan)
        assert trained.state.meta["learning_rate"] == rate
        assert [r["learning_rate"] for r in trained.history if "epoch" in r] == [pytest.approx(0.1 * rate)]
        out = tmp_path / f"round{round_index}"
        export(trained, out, parent=current, plan=plan, inputs={}, val_before={}, val_after={})
        report = json.loads((out / "training.json").read_text(encoding="utf-8"))
        assert report["learning_rate"] == pytest.approx(0.1 * rate) and report["rsi"]["base_learning_rate"] == rate
        current = load_model(out)
        assert current.meta["learning_rate"] == rate


def test_export_records_stage_seeds_and_effective_threads(tmp_path, a_data, monkeypatch):
    monkeypatch.setenv("RSI_TORCH_THREADS", "8")
    base = parent("A")
    plan = TrainPlan(**{**PLAIN, "seed": 123})
    trained = train(base, a_data, plan)
    export(trained, tmp_path / "c", parent=base, plan=plan, inputs={"stage": "stage-7"}, val_before={}, val_after={})
    report = json.loads((tmp_path / "c" / "training.json").read_text(encoding="utf-8"))
    assert report["stage_id"] == "stage-7" and report["stage"] == "stage-7"
    assert report["parent_seed"] == base.meta["seed"] and report["shuffle_seed"] == 123
    assert report["cpu_threads_effective"] == 2 and report["cpu_threads_env"] == 8
    first = json.loads((tmp_path / "c" / "history.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["stage_id"] == "stage-7"
    plan2 = TrainPlan(**PLAIN)
    trained2 = train(base, a_data, plan2)
    export(trained2, tmp_path / "d", parent=base, plan=plan2, inputs={}, val_before={}, val_after={})
    report2 = json.loads((tmp_path / "d" / "training.json").read_text(encoding="utf-8"))
    assert report2["shuffle_seed"] == base.meta["seed"] == report2["parent_seed"]
