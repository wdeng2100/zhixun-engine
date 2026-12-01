"""Run the submitted docker image through the local platform simulator, every round in a fresh container.

    $env:PYTRIO_API_KEY = "<key>"        # live model (the default); PowerShell, never written into a file
    python scripts/rsi_image_live.py --image zhixun:rsi-5 --source official_C --split default --rounds 10 --archive "<saved .tar>"
    python scripts/rsi_image_live.py --image zhixun:rsi-4 --source official_B --rounds 3 --mock      # no model cost

Each round's train process is the image's own entry in ``docker run --cpus=2 --memory=4g --network=none`` as the
image's non-root user, with the parent at /previous, the stage's public files at /data, the saved state at
/state and the round's work directory at /workspace (rsi.validation.container). The host answers the SDK frames:
history, model calls (the live client rsi.validation.live with the key handling, ledger, log and 20-yuan cap of
scripts/rsi_llm_live.py, or with --mock the strategy layer's rule-based stand-in), uploads, state, candidates
and artifact reads; candidates, stage ends and the final exam are measured on the host with rsi.core. The key
stays in this process: neither the container nor the docker client gets a variable whose name contains KEY,
TOKEN or SECRET.

The run goes to <run_root>/<stream>/<submission>__<label> (label default image_live_<tag> or image_mock_<tag>);
an existing run directory is kept unless --overwrite is given. run.json has the simulator's schema plus "image"
(tag, id, user, entry; with --archive the archive's sha256 and whether its manifest names the same image),
"model_name" and per-round container CPU seconds and memory peaks. --score scores the run against saved plain
and static control runs of the same stream and number of rounds (scripts/rsi_validate.py trial makes them).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsi.validation.common import SECRET_ENV, load_config, read_json, resolve, write_json  # noqa: E402
from rsi.validation.container import ContainerError, ImageExecutor, archive_info, inspect_image  # noqa: E402
from rsi.validation.live import MissingKey, SpendLimitReached, add_live_arguments, build_live  # noqa: E402
from rsi.validation.simulator import _safe  # noqa: E402

CONTROLS = ("rsi.validation.dummy_harness__plain", "rsi.validation.static_harness__static")


def run_label(args) -> str:
    return args.label or f"image_{'mock' if args.mock else 'live'}_{_safe(args.image)}"


def run_directory(stream: dict, harness: str, label: str) -> Path:
    """Same naming as rsi.validation.simulator.run."""
    return resolve(load_config()["run_root"]) / stream["name"] / f"{_safe(harness)}__{_safe(label)}"


def score_against_controls(result: dict, out: Path) -> dict | None:
    """Score with the saved plain and static runs of the stream when they have the same number of rounds."""
    from rsi.validation import score
    from rsi.validation.scoring import render_markdown
    base = Path(result["run_dir"]).parent
    controls = [base / name / "run.json" for name in CONTROLS]
    if not all(p.is_file() for p in controls):
        return None
    plain, static = (read_json(p) for p in controls)
    if plain["rounds"] != result["rounds"] or static["rounds"] != result["rounds"]:
        return None
    scored = score(result, static, plain)
    write_json(out / "score.json", scored)
    (out / "score.md").write_text(render_markdown(scored), encoding="utf-8")
    return scored


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, help="local image tag or id, e.g. zhixun:rsi-5")
    parser.add_argument("--source", required=True)
    parser.add_argument("--split", default="default")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--mock", action="store_true", help="rule-based stand-in model instead of the live model")
    parser.add_argument("--archive", type=Path, help="the saved image (.tar from docker save); its sha256 is recorded")
    parser.add_argument("--harness", help="submission module for host-side measurement (default: the image's "
                                          "CONTEST_SUBMISSION)")
    parser.add_argument("--label", help="run label (default image_live_<tag> or image_mock_<tag>)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run directory of the same label")
    parser.add_argument("--score", action="store_true", help="score against saved plain and static control runs")
    add_live_arguments(parser)
    args = parser.parse_args(argv)

    live = None
    if args.mock:
        from scripts.rsi_validate import strategy_mock_llm
        llm = strategy_mock_llm()
    else:
        try:
            llm = live = build_live(args)
        except MissingKey as error:
            print(error, file=sys.stderr)
            return 2
    try:
        metadata = inspect_image(args.image)
        if args.archive:
            if not args.archive.is_file():
                print(f"archive not found: {args.archive}", file=sys.stderr)
                return 5
            metadata["archive"] = archive_info(args.archive, metadata["image_id"])
            if not metadata["archive"]["matches_image"]:
                print(f"the archive's manifest does not name image {metadata['image_id']}", file=sys.stderr)
                return 5
        secrets = [os.environ.get(name) for name in SECRET_ENV] + [live.secret if live else None]
        executor = ImageExecutor(args.image, metadata=metadata, secrets=secrets)
    except ContainerError as error:
        print(error, file=sys.stderr)
        return 4
    from rsi.validation import build_stream, run
    stream = build_stream(args.source, args.split, args.seed)
    harness = args.harness or metadata.get("submission") or "contest_submission"
    label = run_label(args)
    target = run_directory(stream, harness, label)
    if target.exists() and not args.overwrite:
        print(f"run directory exists, nothing overwritten: {target}", file=sys.stderr)
        return 6
    model_name = live.model if live else "local-mock"
    try:
        result = run(harness, stream, llm, rounds=args.rounds, run_dir=target, label=label, executor=executor,
                     model_name=model_name)
    except SpendLimitReached as error:
        print("stopped:", error, file=sys.stderr)
        return 3
    scored = score_against_controls(result, target) if args.score else None
    summary = {"run_dir": result["run_dir"], "image": result["image"]["tag"], "image_id": result["image"]["image_id"],
               "archive_sha256": (result["image"].get("archive") or {}).get("sha256"), "llm": result["llm"],
               "rounds_failed": result["rounds_failed"], "calls": result["resources"]["model_calls"],
               "container_cpu_s": result["resources"]["container_cpu_s"],
               "container_memory_peak_mib": result["resources"]["container_memory_peak_mib"],
               "rounds": [{"round": e["round_index"], "stage": e["stage"], "decision": e["decision"],
                           "selected": e["selected_artifact_id"], "wall_s": round(e["wall_s"], 1),
                           "cpu_s": e["container"]["cpu_s"], "memory_peak_mib": e["container"]["memory_peak_mib"]}
                          for e in result["entries"]]}
    if live is not None:
        summary["spent_yuan"] = round(live.ledger.spent, 4)
    if args.score:
        summary["score"] = None if scored is None else {"average_improvement": scored["average_improvement"],
                                                        "worst_stage": scored["worst_stage"]}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
