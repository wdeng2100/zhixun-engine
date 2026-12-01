"""Sealed evaluation protections. No test here reads a sealed row: guards fire before any loader, the stream
specification is checked against the sealed id patterns with synthetic ids, scoring uses constructed numbers."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from rsi.validation import build_stream, sealed, streams
from rsi.validation.common import ROOT, load_config

SEALED = json.loads((ROOT / "configs/rsi/sealed.json").read_text(encoding="utf-8"))
SOURCES = ("twin_gas", "gas_turbine", "official_B", "official_C")


@pytest.fixture
def tmp_ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setattr(sealed, "ledger_path", lambda: path)
    return path


@pytest.fixture
def no_loader(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a data loader was reached")
    monkeypatch.setattr(streams, "_LOADERS", {k: forbidden for k in ("official", "twin_gas", "gas_turbine")})


def test_evaluation_field_holds_the_registered_criteria():
    evaluation = SEALED["evaluation"]
    assert evaluation["frozen_code"] == "f21fdf1f" and SEALED["status"] == "approved"
    assert len(evaluation["criteria_text"]) == 6 and "泛化成立 1" in evaluation["criteria_text"][1]
    assert evaluation["criteria"] == {"min_streams_positive_vs_plain": 3, "min_streams_terminal_not_worse_than_plain": 3,
                                      "max_degraded_stages_per_stream": 1, "degrade_tolerance": 0.02,
                                      "mean_vs_static_positive": True}


@pytest.mark.parametrize("source", SOURCES)
def test_flag_and_split_must_go_together_before_any_data_is_read(source, tmp_path, no_loader, tmp_ledger):
    with pytest.raises(PermissionError):
        build_stream(source, "sealed", root=tmp_path)                       # sealed split without the flag
    with pytest.raises(PermissionError):
        build_stream(source, "default", include_sealed=True, root=tmp_path)  # flag on a development split


def test_evaluated_source_is_refused_before_any_data_is_read(tmp_path, no_loader, tmp_ledger):
    sealed.mark("twin_gas", "completed")
    with pytest.raises(PermissionError, match="already evaluated"):
        build_stream("twin_gas", "sealed", include_sealed=True, root=tmp_path)


def test_unapproved_sealed_config_blocks_the_stream(tmp_path, no_loader, tmp_ledger, monkeypatch):
    monkeypatch.setattr(sealed, "sealed_config", lambda: {**SEALED, "status": "proposal"})
    with pytest.raises(PermissionError):
        build_stream("twin_gas", "sealed", include_sealed=True, root=tmp_path)


def test_ledger_states(tmp_ledger):
    sealed.may_start("official_B")
    sealed.mark("official_B", "started")
    with pytest.raises(PermissionError, match="never completed"):
        sealed.may_start("official_B")
    sealed.may_start("official_B", restart_after_infra_crash=True)          # recorded infrastructure restart
    sealed.mark("official_B", "completed")
    with pytest.raises(PermissionError):
        sealed.may_start("official_B", restart_after_infra_crash=True)      # never repeated after completion
    history = json.loads(tmp_ledger.read_text(encoding="utf-8"))["official_B"]["history"]
    assert [h["status"] for h in history] == ["started", "completed"]
    with pytest.raises(PermissionError):
        sealed.may_start("official_A")                                      # no sealed part


def test_stream_specs_match_the_sealed_patterns_without_reading_data():
    """Arrival groups are exactly the sealed ones, initial groups are not sealed, stage plans are consistent."""
    config = load_config()["sources"]
    twin = config["twin_gas"]["splits"]["sealed"]
    pattern = {s: re.compile(SEALED["items"][s]["id_regex"]) for s in SOURCES}
    assert {a["select"]["groups"][0] for a in twin["arrivals"]} == {"B4", "B5"}
    assert twin["initial"]["groups"] == ["B1"]
    assert all(pattern["twin_gas"].search(f"tg_{b}_R1_001") for b in ("B4", "B5")) and not pattern["twin_gas"].search("tg_B1_R1_001")
    assert re.compile(twin["pool_regex"]).search("tg_B1_R1_001") and not re.compile(twin["pool_regex"]).search("tg_B2_R1_001")
    turbine = config["gas_turbine"]["splits"]["sealed"]
    assert pattern["gas_turbine"].search("gt_2015_00001") and not pattern["gas_turbine"].search("gt_2011_00001")
    assert [a["release"] for a in turbine["arrivals"]] == [True, True, True, False]
    assert {a["select"]["chunk"]["group"] for a in turbine["arrivals"]} == {"2015"}
    assert turbine["initial"]["groups"] == ["2011"] and turbine["chunking"]["2015"]["chunks"] == 4
    keep = re.compile(turbine["pool_regex"])
    assert keep.search("gt_2011_00001") and keep.search("gt_2015_00001") and not keep.search("gt_2013_00001")
    bearings = config["official_B"]["splits"]["sealed"]
    assert [a["select"]["groups"][0] for a in bearings["arrivals"]] == ["Bearing1_3", "Bearing2_2"]
    assert all(pattern["official_B"].search(f"xjtu_{a['select']['groups'][0]}_s000001") for a in bearings["arrivals"])
    engines = config["official_C"]["splits"]["sealed"]
    assert engines["pool_regex"] == SEALED["items"]["official_C"]["id_regex"]
    fractions = [a["select"]["fraction"] for a in engines["arrivals"]]
    assert fractions == [0.15, 0.15, 0.15, 0.10] and 1 - sum(fractions) == pytest.approx(0.45)
    for spec in (twin, turbine, bearings, engines):
        released = sum(1 for a in spec["arrivals"] if a["release"])
        assert max(spec["round_stage"]) == released + 1 and len(spec["round_stage"]) == 10


def score_block(vs_plain, vs_static, terminal_plain, regressed=0):
    return {"average_improvement": {"vs_plain": vs_plain, "vs_static": vs_static},
            "terminal": {"gain_vs_plain": terminal_plain},
            "stages": [{"regressed": i < regressed} for i in range(3)]}


def runs(failed=()):
    return {s: {"system": {"rounds": 10, "rounds_failed": list(failed) if s == "twin_gas" else []}} for s in SOURCES}


def test_acceptance_criteria_on_constructed_scores():
    good = {s: score_block(0.1, 0.3, 0.05) for s in SOURCES}
    verdict = sealed.evaluate_acceptance(good, runs())
    assert verdict["generalization_holds"] and verdict["experiment_complete"]
    mixed = {"twin_gas": score_block(-0.1, 0.2, -0.05), "gas_turbine": score_block(0.1, 0.2, 0.02),
             "official_B": score_block(0.05, 0.2, 0.0), "official_C": score_block(0.02, -0.9, 0.01)}
    verdict = sealed.evaluate_acceptance(mixed, runs())
    assert verdict["criterion_1_positive_vs_plain"]["pass"] and verdict["criterion_2_terminal_not_worse"]["pass"]
    assert verdict["criterion_4_mean_vs_static"]["pass"] is False and verdict["generalization_holds"] is False
    bad = dict(good, twin_gas=score_block(0.1, 0.3, 0.05, regressed=2))
    assert sealed.evaluate_acceptance(bad, runs())["criterion_3_degraded_stages"]["pass"] is False
    assert sealed.evaluate_acceptance(good, runs(failed=[4]))["experiment_complete"] is False
    few = {"twin_gas": score_block(-1, 0.3, 0.1), "gas_turbine": score_block(-1, 0.3, 0.1),
           "official_B": score_block(0.1, 0.3, -0.1), "official_C": score_block(0.1, 0.3, 0.1)}
    out = sealed.evaluate_acceptance(few, runs())
    assert out["criterion_1_positive_vs_plain"]["pass"] is False and out["criterion_2_terminal_not_worse"]["pass"] is True


def test_script_refuses_without_confirmation_and_after_completion(tmp_ledger, monkeypatch, capsys):
    from scripts import rsi_sealed_eval as script

    def forbidden(*args, **kwargs):
        raise AssertionError("data was reached")
    monkeypatch.setattr(script, "build_stream", forbidden)
    assert script.main(["--source", "twin_gas"]) == 2
    assert script.main(["--source", "twin_gas", "--confirm", "yes"]) == 2
    assert not tmp_ledger.exists()
    sealed.mark("twin_gas", "completed")
    assert script.main(["--source", "twin_gas", "--confirm", script.CONFIRM]) == 3


def test_script_crash_leaves_the_ledger_started_and_blocks_a_plain_rerun(tmp_ledger, monkeypatch):
    from scripts import rsi_sealed_eval as script

    def crash(*args, **kwargs):
        raise RuntimeError("infrastructure")
    monkeypatch.setattr(script, "build_stream", crash)
    with pytest.raises(RuntimeError):
        script.evaluate("gas_turbine")
    assert json.loads(tmp_ledger.read_text(encoding="utf-8"))["gas_turbine"]["status"] == "started"
    assert script.main(["--source", "gas_turbine", "--confirm", script.CONFIRM]) == 3


def test_plan_reads_no_data(tmp_ledger, monkeypatch, capsys):
    from scripts import rsi_sealed_eval as script
    monkeypatch.setattr(script, "build_stream", lambda *a, **k: (_ for _ in ()).throw(AssertionError("data")))
    assert script.main(["--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["ledger"]["twin_gas"] == "not started"
