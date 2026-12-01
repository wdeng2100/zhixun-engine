"""Live model bench: drive the simulator with the real model through PyTRiO's OpenAI-compatible API.

    $env:PYTRIO_API_KEY = "<key>"                       # PowerShell; never write it into a file
    python scripts/rsi_llm_live.py --source official_A --harness rsi.harness.submission --rounds 10

The client (key from the environment only, spend ledger with a 20-yuan cap, log without prompts, replies or
key, thinking off, temperature 0) is rsi.validation.live; its module docstring lists the guarantees. The
harness runs in host processes here; scripts/rsi_image_live.py runs it in containers of the submitted image.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.validation.live import (DEFAULT_BASE_URL, DEFAULT_CAP_YUAN, DEFAULT_LEDGER, DEFAULT_LOG,  # noqa: E402,F401
                                 DEFAULT_MODEL, DEFAULT_PRICE_IN, DEFAULT_PRICE_OUT, KEY_VARIABLE, HttpTransport,
                                 Ledger, LiveLLM, MissingKey, SpendLimitReached, add_live_arguments, build_live,
                                 scrub)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--split", default="default")
    parser.add_argument("--harness", default="rsi.harness.submission")
    parser.add_argument("--rounds", type=int, default=10)
    add_live_arguments(parser)
    args = parser.parse_args(argv)
    try:
        live = build_live(args)
    except MissingKey as error:
        print(error, file=sys.stderr)
        return 2
    from rsi.validation import build_stream, run
    stream = build_stream(args.source, args.split)
    try:
        result = run(args.harness, stream, live, rounds=args.rounds, label="live")
    except SpendLimitReached as error:
        print("stopped:", error, file=sys.stderr)
        return 3
    print(json.dumps({"run_dir": result["run_dir"], "rounds_failed": result["rounds_failed"],
                      "calls": result["resources"]["model_calls"], "spent_yuan": round(live.ledger.spent, 4)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
