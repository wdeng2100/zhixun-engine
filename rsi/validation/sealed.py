"""Sealed evaluation support: ledger (run once), acceptance criteria and the guard used by ``build_stream``.

The sealed parts (configs/rsi/sealed.json) are evaluated exactly once, after the system is frozen. Nothing in
this module reads data rows; it only reads the sealed configuration and the ledger.
"""
from __future__ import annotations

import time
from pathlib import Path

from .common import SEALED_CONFIG, read_json, resolve, write_json


def sealed_config() -> dict:
    return read_json(SEALED_CONFIG)


def ledger_path() -> Path:
    return resolve(sealed_config()["evaluation"]["ledger"])


def read_ledger() -> dict:
    path = ledger_path()
    return read_json(path) if path.is_file() else {}


def require_unevaluated(source: str) -> None:
    """Raise unless sealed.json is approved and ``source`` has not been evaluated."""
    config = sealed_config()
    if config.get("status") != "approved":
        raise PermissionError("sealed.json is not approved")
    if source not in config.get("items", {}):
        raise PermissionError(f"{source} has no sealed part")
    entry = read_ledger().get(source)
    if entry and entry.get("status") == "completed":
        raise PermissionError(f"{source} was already evaluated once; the sealed evaluation is not repeated")


def mark(source: str, status: str, **extra) -> None:
    """Record the state of a source: started, completed or restart_allowed (infrastructure crash, no measurement)."""
    ledger = read_ledger()
    entry = ledger.get(source, {})
    history = entry.get("history", [])
    history.append({"status": status, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})
    ledger[source] = {"status": status, "history": history}
    write_json(ledger_path(), ledger)


def may_start(source: str, *, restart_after_infra_crash: bool = False) -> None:
    """A source may start when it has no ledger entry, or after an infrastructure crash that produced no
    measurement and was recorded as such (``restart_after_infra_crash``)."""
    require_unevaluated(source)
    entry = read_ledger().get(source)
    if entry and entry["status"] == "started" and not restart_after_infra_crash:
        raise PermissionError(f"{source} was started and never completed; restarting needs --restart-after-infra-crash "
                              "and is allowed only when no measurement was produced")


def evaluate_acceptance(scores: dict, runs: dict | None = None) -> dict:
    """Apply the pre-registered criteria (sealed.json evaluation.criteria) to ``{source: score dict}``.

    ``runs`` maps each source to its three run records ({"system": ..., "plain": ..., "static": ...}) to check
    completion; without it only the generalization criteria are evaluated."""
    rules = sealed_config()["evaluation"]["criteria"]
    tol = rules["degrade_tolerance"]
    positive_plain = [s for s, v in scores.items() if (v["average_improvement"]["vs_plain"] or 0) > 0]
    terminal_ok = [s for s, v in scores.items() if (v["terminal"]["gain_vs_plain"] or 0) >= 0]
    degraded = {s: sum(1 for g in v["stages"] if g["regressed"]) for s, v in scores.items()}
    mean_static = sum((v["average_improvement"]["vs_static"] or 0) for v in scores.values()) / max(1, len(scores))
    complete = None
    if runs is not None:
        complete = all(r["system"]["rounds"] == 10 and not r["system"]["rounds_failed"] for r in runs.values()) and len(runs) == 4
    result = {
        "experiment_complete": complete,
        "criterion_1_positive_vs_plain": {"streams": positive_plain, "pass": len(positive_plain) >= rules["min_streams_positive_vs_plain"]},
        "criterion_2_terminal_not_worse": {"streams": terminal_ok, "pass": len(terminal_ok) >= rules["min_streams_terminal_not_worse_than_plain"]},
        "criterion_3_degraded_stages": {"per_stream": degraded, "pass": all(n <= rules["max_degraded_stages_per_stream"] for n in degraded.values())},
        "criterion_4_mean_vs_static": {"value": mean_static, "pass": mean_static > 0},
    }
    result["generalization_holds"] = all(result[k]["pass"] for k in result if k.startswith("criterion_"))
    result["degrade_tolerance_note"] = f"a stage counts as degraded when it is worse than the carried-in model by more than {tol:.0%}"
    return result
