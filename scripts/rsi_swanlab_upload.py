"""Upload a finished simulator run (and its score) to SwanLab.

    python scripts/rsi_swanlab_upload.py --run <run.json> [--score <score.json>] [--mode offline|online|disabled]
                                         [--name <experiment name>] [--records]

Follows scripts/publish_swanlab_rehearsal.py: private probe settings, no hardware or git probing, content sent
inline, and a scan that refuses to publish any text holding a local path, user name, host name, e-mail
address or the value of a credential variable (a name with KEY, TOKEN or SECRET) of this process. The default
mode is ``offline`` (nothing leaves the machine); ``online`` has to be asked for.
The SwanLab login comes from the SwanLab client's own configuration or SWANLAB_API_KEY; this script never
reads, prints or stores a key.

A run of the docker image (scripts/rsi_image_live.py) carries its image metadata into the config and its
per-round container CPU seconds and memory peak into the steps. ``--records`` adds each round's record
(hypothesis, change summary, selection reason, cited history and notes, model calls and tokens) as a text
log per step.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import tempfile
from pathlib import Path

PRIVATE = re.compile(
    r"[A-Za-z]:[\\/]|\\\\|/(?:home|Users|mnt|root|tmp)/|[\w.+-]+@[\w-]+\.\w+|"
    + "|".join(re.escape(name) for name in (Path.home().name, socket.gethostname()) if name),
    re.IGNORECASE,
)
CREDENTIAL = re.compile("KEY|TOKEN|SECRET", re.IGNORECASE)
DEFAULT_PROJECT = "zhixun-rsi-dev"
IMAGE_FIELDS = ("tag", "image_id", "repo_tags", "created", "os", "architecture", "size_bytes", "user", "entry",
                "submission", "sandbox")


def secret_values() -> list[str]:
    """Values of this process's credential variables (names with KEY, TOKEN or SECRET), 8 characters or more."""
    return [v for k, v in os.environ.items() if CREDENTIAL.search(k) and len(v) >= 8]


def require_public(value, _secrets=None):
    """Raise when a string anywhere inside ``value`` looks like local or personal information or a credential."""
    secrets = secret_values() if _secrets is None else _secrets
    if isinstance(value, dict):
        for key, item in value.items():
            require_public(key, secrets)
            require_public(item, secrets)
    elif isinstance(value, (list, tuple)):
        for item in value:
            require_public(item, secrets)
    elif isinstance(value, str) and (PRIVATE.search(value) or any(s in value for s in secrets)):
        raise ValueError("local or personal information found in content to publish")
    return value


def private_settings(swanlab, mode: str):
    return swanlab.Settings(
        mode=mode, interactive=False,
        probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False, conda=False, git=False,
                                     swanlab=False, monitor=False),
        terminal=swanlab.Settings.Terminal(proxy_type="none"),
        core=swanlab.Settings.Core(skip_store=mode == "online"))


def _flat(prefix: str, block: dict | None, drop=("n",)) -> dict:
    return {f"{prefix}/{k}": v for k, v in (block or {}).items() if k not in drop and isinstance(v, (int, float))}


def build_payload(run: dict, score: dict | None = None, name: str | None = None):
    """Return (name, config, steps) with steps = [(metrics dict, text or None), ...], one per round."""
    metric = run["task"]["metric"]
    stages = run["stages"]
    steps = []
    for entry in run["entries"]:
        parent = entry["parent_metrics"]["all"]
        candidates = list(entry["candidate_metrics"].values())
        row = {"stage": entry["stage"], "round_ok": int(entry["status"] == "ok"),
               "parent_metric": parent.get(metric), "adopted": int(entry["decision"] == "candidate"),
               "cpu_train_s": entry["cpu_train_s"], "cpu_predict_s": entry["cpu_predict_s"],
               "model_calls": len(entry["model_calls"]),
               "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in entry["model_calls"])}
        if candidates:
            row["candidate_metric"] = candidates[0]["all"].get(metric)
            row.update(_flat("candidate_new", candidates[0].get("new")))
        last = entry["round_index"] == max(e["round_index"] for e in run["entries"] if e["stage"] == entry["stage"])
        stage = stages.get(str(entry["stage"]))
        if last and stage and stage.get("hidden_new"):
            row["hidden_new_metric"] = stage["hidden_new"]["all"].get(metric)
            row["hidden_carry_in_metric"] = stage["hidden_carry_in"]["all"].get(metric)
        container = entry.get("container")
        if container:
            row.update(container_cpu_s=container.get("cpu_s"), memory_peak_mib=container.get("memory_peak_mib"),
                       round_wall_s=container.get("wall_s"))
        text = (f"round {entry['round_index']} stage {entry['stage']}\ndecision: {entry['decision']}\n"
                f"status: {entry['status']}" + (f"\nerror: {entry['error']}" if entry["error"] else ""))
        steps.append(({k: v for k, v in row.items() if v is not None}, text))
    config = {"stream": run["stream"], "source": run["source"], "split": run["split"], "seed": run["seed"],
              "harness": run["harness"], "llm": run["llm"], "rounds": run["rounds"], "primary_metric": metric,
              "direction": run["task"]["direction"],
              "record_kind": "local simulator run (rsi.validation), hidden rows measured by the host",
              "sdk": "contest-harness 1.0.4 (protocol workspace.v2), local stand-in host",
              "resources": run["resources"], "rounds_failed": run["rounds_failed"]}
    image = run.get("image")
    if image:
        config["image"] = {k: image.get(k) for k in IMAGE_FIELDS}
        if image.get("archive"):
            config["image"]["archive"] = {k: image["archive"].get(k) for k in ("file", "sha256", "size_bytes",
                                                                               "matches_image")}
        config["model_name"] = run.get("model_name")
        config["record_kind"] = ("local simulator run of the submitted docker image: every round's train process "
                                 "in a fresh container (" + " ".join(image.get("sandbox") or []) + ", user "
                                 f"{image.get('user')}); candidates and hidden rows measured by the host")
        config["sdk"] = "contest-harness 1.0.4 inside the image (protocol workspace.v2), local stand-in host"
    if score:
        config["score"] = {
            "average_improvement": score["average_improvement"], "worst_stage": score["worst_stage"],
            "recovery": score["recovery"], "stability": score["stability"],
            "resources_ratio_to_plain": score["resources"]["ratio_to_plain"], "terminal": score["terminal"]}
    default = (f"{run['stream']}__image_{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(image.get('tag')))}" if image
               else f"{run['stream']}__{run['harness'].split('.')[-1]}")
    name = require_public(name) if name else default
    return name, require_public(config), [(require_public(row), require_public(text)) for row, text in steps]


def record_text(entry: dict) -> str:
    """One round's record as text: hypothesis, change summary, selection reason, cited history and notes, calls."""
    calls = entry.get("model_calls") or []
    prompt = sum(int(c.get("prompt_tokens") or 0) for c in calls)
    completion = sum(int(c.get("completion_tokens") or 0) for c in calls)
    lines = [f"round {entry['round_index']} stage {entry['stage']}: status {entry['status']}, decision "
             f"{entry['decision']}, selected {entry['selected_artifact_id']}"]
    record = entry.get("record")
    if record:
        configuration = record.get("configuration") if isinstance(record.get("configuration"), dict) else {}
        notes = configuration.get("notes_cited") or []
        lines += [f"kind: {configuration.get('kind') or 'not stated'}",
                  f"hypothesis: {record.get('hypothesis')}",
                  f"change summary: {record.get('change_summary')}",
                  f"selection reason: {record.get('reason')}",
                  "history cited: " + (", ".join(str(h) for h in record.get("history_ids") or []) or "none"),
                  "notes cited: " + (", ".join(str(n) for n in notes) or "none")]
    else:
        lines.append(f"no record: {entry.get('error') or 'the round did not finish'}")
    lines.append(f"model calls: {len(calls)} ({prompt} prompt + {completion} completion tokens)")
    return "\n".join(lines)


def build_records(run: dict) -> list[str]:
    """Record text of every round, in step order, each checked by the privacy scan."""
    return [require_public(record_text(entry)) for entry in run["entries"]]


def publish(run: dict, score: dict | None, *, mode: str, project: str, public: bool, log_dir: Path,
            name: str | None = None, records: bool = False):
    import swanlab  # imported late: nothing in this module needs it for building the payload

    name, config, steps = build_payload(run, score, name)
    texts = build_records(run) if records else None
    require_public(project)
    live = swanlab.init(project=project, name=name, config=config, mode=mode, log_dir=str(log_dir),
                        public=True if public else None, on_online_error="raise",
                        settings=private_settings(swanlab, mode))
    for step, (row, text) in enumerate(steps):
        data = dict(row)
        data["decision_log"] = swanlab.Text(text)
        if texts is not None:
            data["record"] = swanlab.Text(texts[step])
        live.log(data, step=step)
    swanlab.finish()
    return name, len(steps)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--mode", choices=("offline", "online", "disabled"), default="offline")
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--name", help="experiment name; replaces the derived <stream>__<harness> name")
    parser.add_argument("--records", action="store_true", help="log each round's record text as well")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # SwanLab prints emoji; GBK consoles reject them.
        stream.reconfigure(errors="replace")
    run = json.loads(args.run.read_text(encoding="utf-8"))
    score = json.loads(args.score.read_text(encoding="utf-8")) if args.score else None
    log_dir = args.log_dir or Path(tempfile.gettempdir()) / "swanlab_rsi"
    name, count = publish(run, score, mode=args.mode, project=args.project, public=args.public, log_dir=log_dir,
                          name=args.name, records=args.records)
    print(f"{name}: {count} steps uploaded in mode {args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
