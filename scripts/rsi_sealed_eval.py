"""One-time sealed evaluation (configs/rsi/sealed.json).

    python scripts/rsi_sealed_eval.py --plan                         # prints the plan only, reads nothing
    python scripts/rsi_sealed_eval.py --source twin_gas --confirm I-HAVE-APPROVAL
    python scripts/rsi_sealed_eval.py --summary                      # after all four sources are completed

Per source: ledger check (refuses a source that was already evaluated), ledger "started", build the sealed
stream (the only place that reads sealed rows), run plain continuation, static model and the system
(rsi.harness.submission, simulated model, thresholds K1), score, write results, ledger "completed".
A crash leaves the ledger at "started"; a restart needs --restart-after-infra-crash and is allowed only when
the crash produced no measurement.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.validation import build_stream, run, score  # noqa: E402
from rsi.validation import sealed as ledger  # noqa: E402
from rsi.validation.common import ROOT, load_config, resolve, write_json  # noqa: E402
from rsi.validation.scoring import harness_stats, render_markdown  # noqa: E402

CONFIRM = "I-HAVE-APPROVAL"
SOURCES = ("twin_gas", "gas_turbine", "official_B", "official_C")
THRESHOLDS_FILE = ROOT / "configs/rsi/calibration/K1.json"
HARNESS = "rsi.harness.submission"


def results_dir() -> Path:
    return resolve(load_config()["run_root"]) / "sealed_results"


def plan() -> dict:
    config = ledger.sealed_config()
    return {"status": config["status"], "frozen_code": config["evaluation"]["frozen_code"],
            "streams": config["evaluation"]["streams"], "criteria": config["evaluation"]["criteria_text"],
            "ledger": {s: ledger.read_ledger().get(s, {}).get("status", "not started") for s in SOURCES},
            "thresholds": json.loads(THRESHOLDS_FILE.read_text(encoding="utf-8")),
            "rounds": 10, "seed": load_config()["default_seed"], "model": "simulated (rsi.strategy.llm.sim_model)"}


def evaluate(source: str, *, restart: bool = False) -> dict:
    ledger.may_start(source, restart_after_infra_crash=restart)
    ledger.mark(source, "started", restart=restart)
    from scripts.rsi_validate import strategy_mock_llm
    stream = build_stream(source, "sealed", include_sealed=True)
    common = dict(rounds=10, dummy_epochs=1)
    plain = run("rsi.validation.dummy_harness", stream, "mock", label="plain", **common)
    static = run("rsi.validation.static_harness", stream, "mock", label="static", **common)
    system = run(HARNESS, stream, strategy_mock_llm(), label="system_K1",
                 env={"RSI_THRESHOLDS": str(THRESHOLDS_FILE)}, **common)
    result = score(system, static, plain)
    out = results_dir()
    write_json(out / f"{source}_score.json", result)
    write_json(out / f"{source}_stats.json", harness_stats(system))
    write_json(out / f"{source}_runs.json", {k: {"rounds": v["rounds"], "rounds_failed": v["rounds_failed"],
                                                  "run_dir": v["run_dir"], "resources": v["resources"]}
                                             for k, v in {"system": system, "plain": plain, "static": static}.items()})
    (out / f"{source}_score.md").write_text(render_markdown(result), encoding="utf-8")
    ledger.mark(source, "completed", rounds_failed=system["rounds_failed"])
    return result


def summarize() -> dict:
    out = results_dir()
    scores, runs = {}, {}
    for source in SOURCES:
        path = out / f"{source}_score.json"
        if not path.is_file():
            raise SystemExit(f"{source} has not been evaluated yet")
        scores[source] = json.loads(path.read_text(encoding="utf-8"))
        info = json.loads((out / f"{source}_runs.json").read_text(encoding="utf-8"))
        runs[source] = info
    verdict = ledger.evaluate_acceptance(scores, runs)
    write_json(out / "acceptance.json", verdict)
    return verdict


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--confirm")
    parser.add_argument("--restart-after-infra-crash", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
        return 0
    if args.summary:
        print(json.dumps(summarize(), ensure_ascii=False, indent=2))
        return 0
    if not args.source or args.confirm != CONFIRM:
        print("refused: give --source and --confirm exactly as in the script header (no data was read)", file=sys.stderr)
        return 2
    try:
        result = evaluate(args.source, restart=args.restart_after_infra_crash)
    except PermissionError as error:
        print("refused:", error, file=sys.stderr)
        return 3
    print(json.dumps({"source": args.source, "stages": result["stages_scored"],
                      "average_improvement": result["average_improvement"], "terminal": result["terminal"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
