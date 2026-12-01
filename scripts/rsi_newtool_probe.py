"""New-tool probe: ask the real driver model to write tools for a real check-up report, then run each reply
through parsing, the isolated child and the automatic checks. Prints every step.

    $env:PYTRIO_API_KEY = "<key>"                     # PowerShell; never write it into a file
    python scripts/rsi_newtool_probe.py --source official_A --stage 4 --calls 3

A tool that fails its static check or isolated run gets one repair call (error summary plus code, as in
the harness) and one more run; each record ends as "passed first time", "passed after repair" or "still
failing". --calls counts first-time code calls; repair calls come on top and are booked in the ledger too.

The model is reached through the transport and spend ledger of scripts/rsi_llm_live.py (key from the
environment only, never printed; the ledger refuses a call that could pass the cap). The report is the
real check-up (rsi.strategy.diagnose) of the chosen stream stage, with the new-tool trigger forced on.
Rows that were not in the previous stage are the stage's new rows. The parent is the stream's stage-1
parent unless --parent names another model directory.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def live_module():
    spec = importlib.util.spec_from_file_location("rsi_llm_live", ROOT / "scripts" / "rsi_llm_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_report(source: str, split: str, stage: int, parent_dir: str | None, stream_root: str | None):
    """(report, parent_dir, train Dataset) for one stream stage."""
    from rsi.core import load_model, load_rows, task_info
    from rsi.strategy import Notebook, diagnose, mark_arrivals, write_arrivals
    from rsi.validation import build_stream
    stream = build_stream(source, split, root=stream_root) if stream_root else build_stream(source, split)
    stages = stream["stages"]
    if not 1 <= stage <= len(stages):
        raise SystemExit(f"--stage must be between 1 and {len(stages)}")
    parent_path = Path(parent_dir or stream["parent_dir"])
    parent = load_model(parent_path)
    task = task_info({"task": stream["task"]["kind"], "metric": stream["task"]["metric"],
                      "metric_direction": stream["task"]["direction"]}, parent.meta)
    state = None
    if stage > 1:
        prev = stages[stage - 2]
        _, _, info = mark_arrivals(load_rows(Path(prev["train"]), task, "train"),
                                   load_rows(Path(prev["validation"]), task, "validation"), None)
        state = Path(tempfile.mkdtemp(prefix="probe-state-"))
        write_arrivals(info, state)
    train, val, _ = mark_arrivals(load_rows(Path(stages[stage - 1]["train"]), task, "train"),
                                  load_rows(Path(stages[stage - 1]["validation"]), task, "validation"), state)
    report = diagnose(parent, train, val, task, [], Notebook())
    report["new_tool_trigger"] = True
    return report, parent_path, train


def probe(model_fn, report, parent_dir, train, *, calls: int, max_output_tokens: int, timeout_s: float,
          log=print) -> list[dict]:
    """Ask for ``calls`` tools; parse, isolate and check each. Returns one record per call."""
    from rsi.strategy import backend as B
    from rsi.strategy.llm import repair_tool, write_tool
    from rsi.strategy.newtool import ToolLimits, run_tool, static_check
    th = B.thresholds()
    work = Path(tempfile.mkdtemp(prefix="probe-tools-"))
    records, tried = [], []
    for number in range(1, calls + 1):
        started = time.monotonic()
        written = write_tool(model_fn, report, tried=tried, max_output_tokens=max_output_tokens, thresholds=th)
        record = {"call": number, "call_id": written["call"]["call_id"], "seconds": round(time.monotonic() - started, 2),
                  "finish_reason": written["call"].get("finish_reason"), "name": written["name"],
                  "hypothesis": written["hypothesis"], "code_chars": len(written["code"]), "parse": written["problems"],
                  "code": written["code"]}
        log(f"[{number}] reply {record['call_id']} in {record['seconds']} s, finish={record['finish_reason']}, "
            f"name={record['name']}, code {record['code_chars']} chars")
        log(f"[{number}] parse: {written['problems'] or 'ok'}")
        cut = [p for p in written["problems"] if "not closed" in p or "token limit" in p]
        if cut or not written["code"]:
            record["stage"] = "parse"
            log(f"[{number}] not run: the reply is incomplete")
        else:
            record["static"] = static_check(written["code"], ToolLimits(max_chars=int(th["new_tool_max_chars"])))
            log(f"[{number}] static check: {record['static'] or 'pass'}")
            outcome = run_tool(written["code"], written["name"], parent_dir, train, work,
                               ToolLimits(max_chars=int(th["new_tool_max_chars"]), timeout_s=timeout_s,
                                          memory_mb=int(th["new_tool_memory_mb"])),
                               disabled=th.get("disabled_tools") or ())
            record.update(stage=outcome.stage, ok=outcome.ok, problems=outcome.problems,
                          run_seconds=round(outcome.seconds, 2))
            log(f"[{number}] isolated run and checks: stage={outcome.stage} ok={outcome.ok} {outcome.problems or ''}")
            if not outcome.ok and outcome.stage in ("static", "run"):
                # Same repair as the harness: one call with the error summary and the code, then one more run.
                error = f"{outcome.stage}: {'; '.join(outcome.problems)}"[:300]
                fixed = repair_tool(model_fn, report, written["code"], error, max_output_tokens=max_output_tokens,
                                    thresholds=th)
                repair = {"call_id": fixed["call"]["call_id"], "finish_reason": fixed["call"].get("finish_reason"),
                          "parse": fixed["problems"], "code": fixed["code"]}
                log(f"[{number}] repair reply {repair['call_id']}, finish={repair['finish_reason']}, "
                    f"parse: {fixed['problems'] or 'ok'}")
                cut2 = [p for p in fixed["problems"] if "not closed" in p or "token limit" in p]
                if fixed["code"] and not cut2:
                    second = run_tool(fixed["code"], written["name"], parent_dir, train, work,
                                      ToolLimits(max_chars=int(th["new_tool_max_chars"]), timeout_s=timeout_s,
                                                 memory_mb=int(th["new_tool_memory_mb"])),
                                      disabled=th.get("disabled_tools") or ())
                    repair.update(stage=second.stage, ok=second.ok, problems=second.problems)
                    log(f"[{number}] repaired run and checks: stage={second.stage} ok={second.ok} "
                        f"{second.problems or ''}")
                else:
                    repair.update(stage="parse", ok=False)
                record["repair"] = repair
        record["result"] = ("passed first time" if record.get("ok") else
                            "passed after repair" if (record.get("repair") or {}).get("ok") else "still failing")
        log(f"[{number}] result: {record['result']}")
        tried.append(f"probe{number}:{record['name']}:{record.get('stage')}")
        records.append(record)
    return records


def main(argv=None, *, model_fn=None, log=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="official_A")
    parser.add_argument("--split", default="default")
    parser.add_argument("--stage", type=int, default=4)
    parser.add_argument("--parent", help="model directory to use as parent (default: the stream's stage-1 parent)")
    parser.add_argument("--stream-root", help="where streams are built (default: the configured output root)")
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--timeout-s", type=float, default=90.0)
    parser.add_argument("--out", default=str(ROOT / "data" / "raw" / "rsi_runs" / "newtool_probe.json"))
    # Live client options, same names and defaults as scripts/rsi_llm_live.py.
    live = live_module()
    parser.add_argument("--model", default=live.DEFAULT_MODEL)
    parser.add_argument("--base-url")
    parser.add_argument("--cap-yuan", type=float, default=live.DEFAULT_CAP_YUAN)
    parser.add_argument("--price-in", type=float)
    parser.add_argument("--price-out", type=float)
    parser.add_argument("--max-calls", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--ledger", default=live.DEFAULT_LEDGER)
    parser.add_argument("--log", default=live.DEFAULT_LOG)
    args = parser.parse_args(argv)
    if model_fn is None:
        try:
            client = live.build_live(args)
        except live.MissingKey as error:
            log(str(error))
            return 2
        from rsi.strategy.llm import as_model_fn
        model_fn = as_model_fn(client)
    report, parent_dir, train = stage_report(args.source, args.split, args.stage, args.parent, args.stream_root)
    log(f"report: {args.source} stage {args.stage}, rows {report['rows']}, flags {report['flags']}, tier {report['tier']}")
    try:
        records = probe(model_fn, report, parent_dir, train, calls=args.calls,
                        max_output_tokens=args.max_output_tokens, timeout_s=args.timeout_s, log=log)
    except Exception as error:  # SpendLimitReached and transport errors carry no secret (scrubbed upstream)
        log(f"stopped: {type(error).__name__}: {error}")
        return 3
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": args.source, "stage": args.stage, "report_flags": report["flags"],
                               "records": records}, ensure_ascii=False, indent=1), encoding="utf-8")
    first = sum(1 for r in records if r["result"] == "passed first time")
    repaired = sum(1 for r in records if r["result"] == "passed after repair")
    log(f"done: {len(records)} tools; passed first time {first}, passed after repair {repaired}, "
        f"still failing {len(records) - first - repaired}; record {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
