"""Command line for the local platform simulator (rsi.validation).

python scripts/rsi_validate.py build official_A [--split default] [--seed N] [--no-parent]
python scripts/rsi_validate.py trial official_A [--rounds 10] [--epochs 1]   # static + plain control + report
python scripts/rsi_validate.py replay [--run-key formal_3]
Only one simulation process runs at a time.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.validation import build_stream, replay_decisions, run, score  # noqa: E402
from rsi.validation.common import ROOT, load_config, resolve, write_json  # noqa: E402
from rsi.validation.scoring import harness_stats, render_markdown  # noqa: E402


def strategy_mock_llm():
    """The strategy layer's rule-based model stand-in, with token estimates added to every reply."""
    from rsi.strategy.llm import sim_model
    from rsi.validation.simulator import estimate_tokens
    inner = sim_model()

    def llm(messages, options):
        reply = inner(messages, options)
        text = reply["choices"][0]["message"]["content"]
        p = sum(estimate_tokens(m["content"]) for m in messages if isinstance(m.get("content"), str))
        reply["usage"] = {"prompt_tokens": p, "completion_tokens": estimate_tokens(text), "total_tokens": 0}
        return reply
    llm.name = "strategy-mock"
    return llm


def trial(args) -> int:
    """Run the minimal harness (plain continuation) and the static control on one stream, then score."""
    stream = build_stream(args.source, args.split, args.seed)
    common = dict(rounds=args.rounds, dummy_epochs=args.epochs)
    base = Path(resolve(load_config()["run_root"])) / stream["name"]

    def control(module, label):
        saved = base / f"{module}__{label}" / "run.json"
        if args.reuse_controls and saved.is_file():
            return json.loads(saved.read_text(encoding="utf-8"))
        return run(module, stream, "mock", label=label, **common)

    plain = control("rsi.validation.dummy_harness", "plain" + args.controls_tag)
    static = control("rsi.validation.static_harness", "static" + args.controls_tag)
    if args.harness:
        llm = strategy_mock_llm() if args.strategy_mock else "mock"
        extra = {}
        if args.config:                  # threshold overrides: a JSON file of changed keys, read by the harness
            file = (ROOT / "configs/rsi/calibration" / f"{args.config}.json").resolve()
            if not file.is_file():
                raise SystemExit(f"unknown config {args.config}")
            extra["env"] = {"RSI_THRESHOLDS": str(file)}
        target = run(args.harness, stream, llm, label="system" + (f"_{args.config}" if args.config else ""),
                     **common, **extra)
    else:
        target = plain
    result = score(target, static, plain)
    out = Path(plain["run_dir"]).parent
    tag = "" if not args.harness else "_" + args.harness.split(".")[-1] + (f"_{args.config}" if args.config else "")
    write_json(out / f"score{tag}.json", result)
    if args.harness:
        write_json(out / f"stats{tag}.json", harness_stats(target))
    (out / f"score{tag}.md").write_text(render_markdown(result), encoding="utf-8")
    print(render_markdown(result))
    print("rounds failed:", plain["rounds_failed"], static["rounds_failed"], target["rounds_failed"])
    print("score files:", out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("source")
    b.add_argument("--split", default="default")
    b.add_argument("--seed", type=int)
    b.add_argument("--no-parent", action="store_true")
    t = sub.add_parser("trial")
    t.add_argument("source")
    t.add_argument("--split", default="default")
    t.add_argument("--seed", type=int)
    t.add_argument("--rounds", type=int, default=10)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--config", help="calibration config K0..K4 (configs/rsi/calibration/<name>.json) via RSI_THRESHOLDS")
    t.add_argument("--reuse-controls", action="store_true", help="reuse saved plain and static runs of the stream")
    t.add_argument("--controls-tag", default="", help="suffix of the control run labels (a tag keeps earlier control "
                   "records in place and writes new ones, e.g. with the hidden-only measurement)")
    t.add_argument("--strategy-mock", action="store_true", help="use rsi.strategy's rule-based model stand-in")
    t.add_argument("--harness", help="module under test; default: the minimal harness doubles as the system")
    r = sub.add_parser("replay")
    r.add_argument("--run-key")
    r.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        stream = build_stream(args.source, args.split, args.seed, train_parent_model=not args.no_parent)
        print(json.dumps({k: stream[k] for k in ("name", "dir", "dataset_key", "task", "round_stage")}, indent=2))
        for s in stream["stages"]:
            print(s["index"], s.get("name"), "train", s["train_rows"], "val", s["validation_rows"], "hidden_new", s["hidden_new"])
        print("final hidden rows", stream["final_hidden_rows"], "sealed", stream["sealed"])
        return 0
    if args.command == "trial":
        return trial(args)
    result = replay_decisions(run_key=args.run_key)
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    for item in result["rounds"]:
        if "inputs" in item:
            print(item["round"], item["stage"], "platform adopted", item["platform"]["adopted"], "missing", item["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
