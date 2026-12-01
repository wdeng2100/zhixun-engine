"""forward_rank clause for the output-shift tools; other tools keep their path."""
import importlib

decide_mod = importlib.import_module("rsi.strategy.decide")
from strategy_fakes import REG  # noqa: E402


def _entry(tool, new_rmse, ratio, worst=1.1):
    return {"tool": tool, "metrics": {"new": {"metric": new_rmse, "n": 200}},
            "forward": {"ratio": ratio, "worst": worst, "objects": 40, "worst_object": "u7"}}


PARENT = {"metrics": {"new": {"metric": 71.21, "n": 200}}}


def rank(entry, th=None):
    return decide_mod.forward_rank(entry, PARENT, REG, "mild", True, False, 200, th or {})


def test_shift_eligible_with_small_gain_and_probe_within_tolerance():
    out = rank(_entry("new_shift", 71.07, 1.004))
    assert out["status"] == "ok" and abs(out["rank"] - 71.07 / 71.21) < 1e-9
    assert out["row"]["shift_tolerance"] == 0.005
    # the same numbers for another tool: the ordinary path (probe ratio above 1 + forward_tolerance) gates it
    assert rank(_entry("new_weight", 71.07, 1.004))["status"] == "gated"


def test_shift_gated_when_new_rows_not_better():
    out = rank(_entry("new_shift_half", 71.21, 1.0))
    assert out["status"] == "gated" and "new rows not better" in out["why"] and "output shift" in out["why"]


def test_shift_gated_by_probe_tolerance_and_worst_object():
    out = rank(_entry("new_shift", 70.9, 1.006))
    assert out["status"] == "gated" and "1.0050" in out["why"]
    assert rank(_entry("new_shift", 70.9, 1.006), {"forward_shift_tolerance": 0.01})["status"] == "ok"
    out = rank(_entry("new_shift", 70.9, 1.002, worst=1.5))
    assert out["status"] == "gated" and "exceeds" in out["why"]


def test_half_and_full_both_eligible_rank_by_new_rows():
    full, half = rank(_entry("new_shift", 70.73, 1.004)), rank(_entry("new_shift_half", 70.95, 1.002))
    assert full["status"] == half["status"] == "ok" and full["rank"] < half["rank"]
