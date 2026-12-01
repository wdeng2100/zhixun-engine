"""Replay the platform's recorded rounds through the strategy layer's launch decision table.

``replay_decisions(platform_runs, decide_fn)`` reads one evaluation run (default ``formal_3``) from
``results/platform_prep/platform_runs_20261125.json``, rebuilds for every training round the numbers the
decision table needs, calls ``decide_fn`` and lists what the rule would have chosen next to what the platform
run did. Numbers that the record does not contain are set to ``None`` and listed under ``missing``; numbers
computed from other recorded numbers are listed under ``derived`` with the formula.

Reading of the record (recorded columns: parent/candidate cumulative public metric, and the error on the new
validation rows of the parent, of the requested variant and of the arrival-route model):

* ``candidate`` is the model the platform measured as the submitted candidate. Its new-row error is the
  "arrival" column when present (the model that actually served the new rows), else the "requested" column.
  Both columns are kept in ``extra`` because the record does not say which model each column belongs to.
* Old-row error for regression is derived from the cumulative RMSE and the new-row RMSE:
  ``old = sqrt((N*cum^2 - n*new^2) / (N - n))`` with N = old + new validation rows.
* There is no plain-continuation result in the record, so ``plain`` stays missing; it can be filled by a local
  simulation (``fill`` argument) and must then be labelled as such.
"""
from __future__ import annotations

import importlib
import math
import re
from pathlib import Path

from .common import load_config, read_json, resolve

ROW_COLUMNS = ("round", "stage", "selected_public_metric", "adopted", "variant", "parent_metric", "candidate_metric",
               "new_rows_parent", "new_rows_requested", "new_rows_arrival")


def _old_rmse(total: float | None, n_old: int, new: float | None, n_new: int, derived: list, label: str):
    if total is None or new is None or n_old <= 0 or n_new <= 0:
        return None
    n = n_old + n_new
    value = (n * total ** 2 - n_new * new ** 2) / n_old
    if value < 0:
        return None
    derived.append(f"{label}: sqrt(({n}*{total:.6g}^2 - {n_new}*{new:.6g}^2)/{n_old})")
    return math.sqrt(value)


def _a_numbers(record: dict, stage: str):
    """Classification: error counts derived from the recorded cumulative accuracy (stages 2-4 of run A)."""
    acc = record.get("A_cumulative_accuracy")
    right = record.get("A_new_rows_correct_of_unchanged_model")
    if not acc or stage not in acc["parent"] or not right or stage not in right:
        return None
    n_total = acc["validation_rows"][stage]
    good, n_new = right[stage]
    parent_errors = round((1 - acc["parent"][stage]) * n_total)
    cand_errors = round((1 - acc["rejected_candidate"][stage]) * n_total)
    n_old = n_total - n_new
    return {"n_new": n_new, "n_old": n_old, "parent_new_error": (n_new - good) / n_new,
            "parent_old_error": (parent_errors - (n_new - good)) / n_old,
            "candidate_all_error": cand_errors / n_total, "parent_all_error": parent_errors / n_total}


def default_adapter(entry: dict, thresholds: dict):
    """Neutral input shape for a decision function: (results, report, task, thresholds)."""
    inputs = entry["inputs"]
    results = [{"name": "candidate", **inputs["candidate"]}]
    report = {"n_new_validation": inputs["n_new_validation"], "n_old_validation": inputs["n_old_validation"],
              "parent": inputs["parent"], "stage": entry["stage"], "round": entry["round"]}
    task = {"kind": entry["kind"], "metric": entry["metric"], "higher_is_better": entry["higher_is_better"]}
    return results, report, task, thresholds


def _evidence(n_new, thresholds: dict) -> str:
    if n_new is None:
        return "weak"
    return "strong" if n_new >= thresholds["evidence_strong"] else "medium" if n_new >= thresholds["evidence_medium"] else "weak"


def strategy_adapter(entry: dict, thresholds: dict):
    """Input shape of ``rsi.strategy.decide(results, report, task, thresholds)``.

    The report's evidence level and drift tier follow the strategy layer's own rule (spec 5.2 steps 1-2) applied
    to the recorded numbers: tier "jump" when the parent's new-row error is at least ``drift_ratio`` times its
    old-row error. Per-row new errors and training hold-out checks do not exist in the record, so a weak-evidence
    jump candidate cannot pass spec 5.3 here; ``entry["incomplete"]`` flags every replay that lacks numbers the
    table needs, so a refusal can be told apart from a rule-based refusal."""
    from types import SimpleNamespace
    inputs, sign = entry["inputs"], (-1.0 if entry["higher_is_better"] else 1.0)

    def block(item, kind, name, tool):
        error = {"all": item.get("error_all"), "new": item["new"], "old": item["old"]}
        loss = {"all": None if item["all"] is None else sign * item["all"], "new": None, "old": None}
        if not entry["higher_is_better"]:
            loss.update(new=item["new"], old=item["old"])
        return {"kind": kind, "name": name, "tool": tool, "ok": True, "qualified": True, "error": error, "loss": loss,
                "metrics": {"all": {"metric": item["all"]}}, "holdout": None, "per_row_new": None}

    parent = block(inputs["parent"], "parent", "parent", None)
    candidate = block(inputs["candidate"], "train", "candidate", entry["platform"]["variant"])
    ratio = None
    if parent["error"]["new"] is not None and parent["error"]["old"]:
        ratio = parent["error"]["new"] / parent["error"]["old"]
    n_new = inputs["n_new_validation"]
    tier = "jump" if (n_new or 0) > 0 and ratio is not None and ratio >= thresholds["drift_ratio"] else "mild"
    report = {"evidence": _evidence(n_new, thresholds), "tier": tier, "drift_ratio": ratio, "stage": entry["stage"],
              "rows": {"new_validation": n_new}}
    entry["incomplete"] = [name for name, value in (
        ("candidate_new_error", candidate["error"]["new"]), ("candidate_old_error", candidate["error"]["old"]),
        ("parent_new_error", parent["error"]["new"]), ("parent_old_error", parent["error"]["old"]),
        ("n_new_validation", n_new)) if value is None]
    task = SimpleNamespace(kind=entry["kind"], metric=entry["metric"], higher_is_better=entry["higher_is_better"],
                           classes=[], paths=[])
    return [parent, candidate], report, task, thresholds


def _verdict(decision) -> bool | None:
    """True when the decision uploads a candidate, False when it keeps the parent, None when unreadable."""
    if decision is None:
        return None
    if isinstance(decision, dict):
        if "top" in decision or "submit" in decision:
            return bool(decision.get("submit") or decision.get("top"))
        for key in ("upload", "adopt", "adopted"):
            if isinstance(decision.get(key), bool):
                return decision[key]
        for key in ("choice", "selected", "winner", "candidate"):
            value = decision.get(key)
            if isinstance(value, str):
                return value not in ("parent", "none", "hold", "")
            if isinstance(value, list):
                return len(value) > 0
    return None


def replay_decisions(platform_runs: str | Path | None = None, decide_fn=None, *, run_key: str | None = None,
                     adapter=strategy_adapter, fill: dict | None = None, thresholds: dict | None = None) -> dict:
    """Replay every training round of a recorded platform run through ``decide_fn``.

    ``decide_fn(results, report, task, thresholds) -> dict`` is the strategy layer's ``decide`` (through
    ``adapter`` when its argument shape differs). Without ``decide_fn`` the strategy layer is imported if it
    exists; when it does not, only the input tables are produced. ``fill`` maps round names to extra numbers
    (for example a locally simulated plain continuation) and every filled number is labelled as such.
    """
    config = load_config()
    record = config["platform_record"]
    path = Path(platform_runs) if platform_runs else resolve(record["file"])
    key = run_key or record["run_key"]
    data = read_json(path)[key]
    thresholds = thresholds if thresholds is not None else read_json(resolve(record["thresholds_file"]))
    note = []
    if decide_fn is None:
        try:
            decide_fn = importlib.import_module("rsi.strategy").decide
        except (ImportError, AttributeError) as error:
            note.append(f"decision function unavailable ({type(error).__name__}); only inputs are listed")
    columns = data["columns"]
    rounds, previous = [], {}
    for raw in data["rows"]:
        row = dict(zip(columns, raw))
        letter = re.match(r"[A-Za-z]+", row["round"]).group(0)
        metric = record["metrics"][letter]
        higher = metric["higher_is_better"]
        stage = row["stage"]
        entry = {"round": row["round"], "task": letter, "stage": stage, "kind": "classification" if higher else "regression",
                 "metric": metric["metric"], "higher_is_better": higher,
                 "platform": {"variant": row["variant"], "adopted": bool(row["adopted"]),
                              "parent_metric": row["parent_metric"], "candidate_metric": row["candidate_metric"],
                              "selected_public_metric": row["selected_public_metric"]},
                 "missing": [], "derived": [], "numbers_status": None, "extra": {}, "decision": None, "decision_error": None,
                 "would_upload": None, "agrees_with_platform": None}
        # Rounds that kept the model without training are not decision points.
        if row["variant"] == "hold" or row["candidate_metric"] is None:
            entry["skipped"] = "hold round: no candidate was trained"
            rounds.append(entry)
            continue
        info = record["new_validation_rows"].get(letter)
        n_new = n_old = None
        if info and stage in info["rows"]:
            n_new = info["rows"][stage]
            n_old = info["old_rows"] if "old_rows" in info else None
        parent = {"all": row["parent_metric"], "new": row["new_rows_parent"], "old": None}
        cand_new = row["new_rows_arrival"] if row["new_rows_arrival"] is not None else row["new_rows_requested"]
        candidate = {"all": row["candidate_metric"], "new": cand_new, "old": None}
        entry["extra"] = {"new_rows_requested": row["new_rows_requested"], "new_rows_arrival": row["new_rows_arrival"]}
        if not higher:
            if n_new is not None and n_old is not None:
                parent["old"] = _old_rmse(parent["all"], n_old, parent["new"], n_new, entry["derived"], "parent old RMSE")
                candidate["old"] = _old_rmse(candidate["all"], n_old, candidate["new"], n_new, entry["derived"], "candidate old RMSE")
        else:
            numbers = _a_numbers(record, stage)
            if numbers:
                n_new, n_old = numbers["n_new"], numbers["n_old"]
                parent.update(new=numbers["parent_new_error"], old=numbers["parent_old_error"])
                candidate.update(new=None, old=None)
                entry["extra"]["candidate_cumulative_error_rate"] = numbers["candidate_all_error"]
                entry["extra"]["parent_cumulative_error_rate"] = numbers["parent_all_error"]
                entry["derived"].append("A parent error rates from recorded cumulative accuracy and new-row correct counts")
        for who, block in (("parent", parent), ("candidate", candidate)):
            for field in ("new", "old"):
                if block[field] is None:
                    entry["missing"].append(f"{who}_{field}_error")
        for name, value in (("n_new_validation", n_new), ("n_old_validation", n_old)):
            if value is None:
                entry["missing"].append(name)
        entry["missing"].append("plain_continuation_result")
        entry["numbers_status"] = "推算" if entry["derived"] else "记录"
        if fill and row["round"] in fill:
            for name, value in fill[row["round"]].items():
                entry["extra"][f"filled_by_local_simulation:{name}"] = value
        entry["inputs"] = {"n_new_validation": n_new, "n_old_validation": n_old, "parent": parent, "candidate": candidate,
                           "plain": None}
        if decide_fn is not None:
            try:
                decision = decide_fn(*adapter(entry, thresholds))
                entry["decision"] = decision
                entry["would_upload"] = _verdict(decision)
                if entry["would_upload"] is not None:
                    entry["agrees_with_platform"] = entry["would_upload"] == entry["platform"]["adopted"]
            except Exception as error:  # the strategy layer may reject inputs with missing numbers; report, do not hide
                entry["decision_error"] = f"{type(error).__name__}: {error}"
        rounds.append(entry)
    judged = [r for r in rounds if r.get("agrees_with_platform") is not None]
    return {"source": str(path), "run_key": key, "notes": note, "rounds": rounds,
            "summary": {"decision_rounds": sum(1 for r in rounds if "inputs" in r), "judged": len(judged),
                        "agree": sum(1 for r in judged if r["agrees_with_platform"]),
                        "disagree": [r["round"] for r in judged if not r["agrees_with_platform"]],
                        "errors": [r["round"] for r in rounds if r["decision_error"]]}}
