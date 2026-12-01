"""Scoring on constructed runs with hand-computed expectations."""
import pytest

from rsi.validation.scoring import render_markdown, score

CONFIG = {"score": {"recover_min_gain": 0.02, "stability_regress_tol": 0.02, "stage_gain_clip": 1.0}}


def make_run(values, carry, *, metric="rmse", direction="lower", failed=(), cpu=(10.0, 5.0), calls=10, tokens=(100, 50),
            terminal=None, public=None, selected=None):
    """values/carry: hidden metric of the selected and the carried-in model for stages 2..; public: (in, out)."""
    stages, entries = {"1": {"stage": 1, "name": "initial", "hidden_new": None, "hidden_carry_in": None,
                              "public": {"all": {metric: 1.0, "n": 10}}, "selected": "a0", "carry_in": "a0", "rounds": [1]}}, []
    for i, (v, c) in enumerate(zip(values, carry), start=2):
        pin, pout = (public or {}).get(i, (1.0, 1.0))
        chosen = (selected or {}).get(i, f"a{i}")
        stages[str(i)] = {"stage": i, "name": f"s{i}", "selected": chosen, "carry_in": f"a{i - 1}", "rounds": [i],
                          "hidden_new": {"all": {metric: v, "n": 20}}, "hidden_carry_in": {"all": {metric: c, "n": 20}},
                          "public": {"all": {metric: pout, "n": 50}, "new": {metric: pout}}}
        entries.append({"stage": i, "parent_metrics": {"all": {metric: pin}}})
    return {"stream": "s", "source": "x", "harness": "h", "task": {"kind": "x", "metric": metric, "direction": direction},
            "rounds": 10, "rounds_failed": list(failed), "stages": stages, "entries": entries,
            "resources": {"cpu_train_s": cpu[0], "cpu_predict_public_s": cpu[1], "model_calls": calls,
                          "prompt_tokens": tokens[0], "completion_tokens": tokens[1], "wall_s": 1.0},
            "terminal": {"final_hidden": {"all": {metric: terminal if terminal is not None else values[-1], "n": 40}}}}


def test_regression_gains_worst_stage_and_recovery():
    system = make_run([5.0, 10.0, 6.0], carry=[8.0, 10.0, 9.0], terminal=6.0)
    plain = make_run([8.0, 12.0, 7.5], carry=[8.0, 12.0, 7.5], terminal=7.5)
    static = make_run([10.0, 10.0, 12.0], carry=[10.0, 10.0, 12.0], terminal=12.0)
    result = score(system, static, plain, config=CONFIG)
    gains = [s["gain_vs_static"] for s in result["stages"]]
    assert gains == pytest.approx([0.5, 0.0, 0.5])
    assert [s["gain_vs_plain"] for s in result["stages"]] == pytest.approx([0.375, 1 - 10 / 12, 0.2])
    assert result["average_improvement"]["vs_static"] == pytest.approx(1 / 3)
    assert result["worst_stage"]["vs_static"] == pytest.approx(0.0) and result["worst_stage"]["stage"] == 3
    assert [s["recovered"] for s in result["stages"]] == [True, False, True]       # 5<8, 10 vs 10, 6<9
    assert result["recovery"]["recovered_share"] == pytest.approx(2 / 3)
    assert result["recovery"]["indicative_points"] == pytest.approx(5 * 2 / 3)
    assert result["terminal"]["gain_vs_static"] == pytest.approx(0.5)
    assert result["terminal"]["gain_vs_plain"] == pytest.approx(1 - 6 / 7.5)


def test_higher_is_better_uses_one_minus_metric():
    kw = dict(metric="macro_f1", direction="higher")
    system = make_run([0.8], [0.6], **kw)
    static = make_run([0.6], [0.6], **kw)
    plain = make_run([0.7], [0.7], **kw)
    result = score(system, static, plain, config=CONFIG)
    assert result["stages"][0]["gain_vs_static"] == pytest.approx((0.4 - 0.2) / 0.4)
    assert result["stages"][0]["gain_vs_plain"] == pytest.approx((0.3 - 0.2) / 0.3)


def test_gain_is_clipped_and_negative_gain_counts_as_worst():
    system = make_run([40.0, 1.0], [5.0, 5.0])
    static = make_run([10.0, 10.0], [10.0, 10.0])
    result = score(system, static, static, config=CONFIG)
    assert result["stages"][0]["gain_vs_static"] == -1.0        # -3.0 clipped to -1
    assert result["worst_stage"]["vs_static"] == -1.0 and result["worst_stage"]["stage"] == 2
    assert result["stages"][0]["regressed"] and not result["stages"][1]["regressed"]


def test_stability_combines_completion_and_regressions():
    system = make_run([9.0, 20.0], [10.0, 10.0], failed=(3, 4))
    static = make_run([10.0, 10.0], [10.0, 10.0])
    result = score(system, static, static, config=CONFIG)
    assert result["stability"]["completed_share"] == pytest.approx(0.8)
    assert result["stability"]["regress_share"] == pytest.approx(0.5)
    assert result["stability"]["value"] == pytest.approx(0.8 * 0.5)


def test_public_recovery_needs_adoption_and_better_cumulative_loss():
    system = make_run([5.0, 5.0], [8.0, 8.0], public={2: (10.0, 8.0), 3: (10.0, 12.0)})
    static = make_run([10.0, 10.0], [10.0, 10.0])
    result = score(system, static, static, config=CONFIG)
    assert [s["recovered_public"] for s in result["stages"]] == [True, False]
    assert result["recovery"]["recovered_public_share"] == 0.5
    kept = make_run([5.0], [8.0], selected={2: "a1"}, public={2: (10.0, 8.0)})      # selected == carried-in model
    assert score(kept, make_run([10.0], [10.0]), make_run([10.0], [10.0]), config=CONFIG)["stages"][0]["recovered_public"] is False


def test_resources_are_ratios_to_plain():
    system = make_run([5.0], [8.0], cpu=(30.0, 10.0), calls=20, tokens=(300, 100))
    plain = make_run([5.0], [8.0], cpu=(10.0, 10.0), calls=10, tokens=(100, 100))
    result = score(system, make_run([10.0], [10.0]), plain, config=CONFIG)
    assert result["resources"]["system"]["cpu_s"] == 40.0
    assert result["resources"]["ratio_to_plain"] == {"cpu_s": 2.0, "model_calls": 2.0, "tokens": 2.0}


def test_controls_must_share_the_stream():
    system, other = make_run([5.0], [8.0]), make_run([5.0], [8.0])
    other["stream"] = "another"
    with pytest.raises(ValueError):
        score(system, other, system, config=CONFIG)


def test_markdown_report_renders_every_stage():
    system = make_run([5.0, 9.0], [8.0, 9.0])
    result = score(system, make_run([10.0, 10.0], [10.0, 10.0]), make_run([8.0, 9.0], [8.0, 9.0]), config=CONFIG)
    text = render_markdown(result)
    assert "| 2 s2 |" in text and "| 3 s3 |" in text and "追回阶段比例" in text


def test_score_of_a_real_run_against_itself(plain_run, twin_stream, tmp_path):
    """The plain run doubles as its own control: gain vs plain is zero, vs static is defined."""
    from rsi.validation import run as run_sim
    static = run_sim("rsi.validation.static_harness", twin_stream, "mock", rounds=10, run_dir=tmp_path / "static")
    result = score(plain_run, static, plain_run)
    assert result["stages_scored"] == 2
    assert all(s["gain_vs_plain"] == 0.0 for s in result["stages"])
    assert result["average_improvement"]["vs_static"] is not None
    assert result["resources"]["ratio_to_plain"]["cpu_s"] == 1.0
    assert static["resources"]["cpu_train_s"] < plain_run["resources"]["cpu_train_s"]
