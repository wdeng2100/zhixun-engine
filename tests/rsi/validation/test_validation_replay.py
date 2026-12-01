"""Decision replay of the recorded platform run."""
import math

import pytest

from rsi.validation import replay_decisions


def always_upload(results, report, task, thresholds):
    return {"submit": ["candidate"], "top": "candidate"}


def never_upload(results, report, task, thresholds):
    return {"submit": [], "top": None}


def test_reads_every_training_round_and_skips_hold_rounds():
    out = replay_decisions(decide_fn=always_upload)
    names = [r["round"] for r in out["rounds"]]
    assert len(names) == 30
    held = [r["round"] for r in out["rounds"] if "skipped" in r]
    assert {"A4", "B3", "B4", "B6", "B7", "B10", "C3", "C5", "C6", "C10"} == set(held)
    assert out["summary"]["decision_rounds"] == 20 and out["summary"]["judged"] == 20


def test_agreement_is_computed_against_the_platform_choice():
    up, down = replay_decisions(decide_fn=always_upload), replay_decisions(decide_fn=never_upload)
    adopted = sum(r["platform"]["adopted"] for r in up["rounds"] if "inputs" in r)
    assert up["summary"]["agree"] == adopted
    assert down["summary"]["agree"] == 20 - adopted
    assert set(up["summary"]["disagree"]).isdisjoint(down["summary"]["disagree"])


def test_old_row_rmse_is_derived_from_cumulative_and_new_rows():
    out = replay_decisions(decide_fn=always_upload)
    b5 = next(r for r in out["rounds"] if r["round"] == "B5")
    n_old, n_new = 1679, 4
    total, new = b5["platform"]["parent_metric"], b5["inputs"]["parent"]["new"]
    expected = math.sqrt(((n_old + n_new) * total ** 2 - n_new * new ** 2) / n_old)
    assert b5["inputs"]["parent"]["old"] == pytest.approx(expected)
    assert b5["inputs"]["n_new_validation"] == 4 and b5["inputs"]["n_old_validation"] == 1679
    assert any("parent old RMSE" in d for d in b5["derived"])
    assert b5["inputs"]["candidate"]["new"] == pytest.approx(5.924383)          # the arrival-route model


def test_missing_numbers_are_listed_not_invented():
    out = replay_decisions(decide_fn=always_upload)
    c4 = next(r for r in out["rounds"] if r["round"] == "C4")
    n_old, n_new = 23049, 264
    total, new = c4["platform"]["parent_metric"], c4["inputs"]["parent"]["new"]
    assert c4["inputs"]["n_new_validation"] == n_new and c4["inputs"]["n_old_validation"] == n_old
    assert c4["inputs"]["parent"]["old"] == pytest.approx(math.sqrt(((n_old + n_new) * total ** 2 - n_new * new ** 2) / n_old))
    assert c4["numbers_status"] == "推算" and "plain_continuation_result" in c4["missing"]
    assert "parent_old_error" not in c4["missing"]
    c9 = next(r for r in out["rounds"] if r["round"] == "C9")
    assert c9["inputs"]["n_new_validation"] == 1207
    a1 = next(r for r in out["rounds"] if r["round"] == "A1")
    assert "n_new_validation" in a1["missing"] and a1["inputs"]["parent"]["old"] is None
    a3 = next(r for r in out["rounds"] if r["round"] == "A3")
    assert a3["inputs"]["n_new_validation"] == 127 and a3["inputs"]["n_old_validation"] == 1244
    assert a3["inputs"]["parent"]["new"] == pytest.approx(6 / 127)
    assert a3["inputs"]["parent"]["old"] == pytest.approx((round((1 - 0.974471) * 1371) - 6) / 1244)
    assert a3["inputs"]["candidate"]["new"] is None and "candidate_new_error" in a3["missing"]


def test_decision_errors_are_reported_not_hidden():
    def broken(*args):
        raise KeyError("needs a number")
    out = replay_decisions(decide_fn=broken)
    assert len(out["summary"]["errors"]) == 20
    assert all(r["decision_error"] == "KeyError: 'needs a number'" for r in out["rounds"] if "inputs" in r)


def test_strategy_layer_decide_runs_on_the_record():
    """Whatever rsi.strategy.decide returns for a number-poor record, the replay must complete without errors."""
    pytest.importorskip("rsi.strategy")
    out = replay_decisions()
    assert out["summary"]["errors"] == [] and out["summary"]["judged"] == 20
    b5 = next(r for r in out["rounds"] if r["round"] == "B5")
    assert b5["incomplete"] == [] and "decision" in b5
