"""Host-side measurement: run the artifact's prediction process and compute metrics.

The prediction process is started the way the platform starts it (stdin rows, one reply per row, env
variables of contest.predict-context.v1) and only the model files of the artifact are visible to it
through CONTEST_SIM_MODEL (the stand-in for the read-only /model mount).
"""
from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .common import ROOT, CpuMeter, child_env, read_json, read_jsonl, resolve

ENTRY = Path(__file__).with_name("sim_entry.py")
LOCKSTEP_ROWS = 3        # the first rows are exchanged one by one: a reply must precede the next request


class MeasureError(RuntimeError):
    pass


def metrics_of(kind: str, expected: list, predicted: list) -> dict:
    """Metrics with the official definitions (macro F1 over labels seen in either list; RMSE and MAE)."""
    n = len(expected)
    if n == 0:
        return {"n": 0}
    if kind == "classification":
        labels = sorted(set(expected) | set(predicted))
        e, p = np.array(expected, dtype=object), np.array(predicted, dtype=object)
        f1 = []
        for label in labels:
            tp = float(np.sum((e == label) & (p == label)))
            denom = float(np.sum(p == label) + np.sum(e == label))
            f1.append(2 * tp / denom if denom else 0.0)
        return {"n": n, "accuracy": float(np.mean(e == p)), "macro_f1": float(np.mean(f1))}
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    # Asymmetric exponential score (sum over rows; over-estimates divide by 10, under-estimates by 13), the form
    # the platform reports for remaining-life tasks. Exponents are capped so the value stays finite.
    penalty = np.where(error >= 0, np.expm1(np.minimum(error / 10.0, 700.0)), np.expm1(np.minimum(-error / 13.0, 700.0)))
    return {"n": n, "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "nasa": float(np.sum(penalty)), "over_share": float(np.mean(error > 0)), "bias": float(np.mean(error))}


def _parse(kind: str, text: str):
    reply = json.loads(text)
    outputs = reply["outputs"] if isinstance(reply, dict) and set(reply) == {"outputs"} else reply
    if kind == "classification":
        scores = {item["label"]: item["score"] for item in outputs}
        top = max(scores.values())
        winners = [label for label, value in scores.items() if value == top]
        if len(winners) != 1 or len(scores) != len(outputs):
            raise MeasureError("classification reply needs unique labels and one top score")
        return winners[0]
    value = outputs["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise MeasureError("regression reply must be a finite non-negative number")
    return float(value)


def predict_rows(model_dir: Path, descriptor: dict, artifact_id: str, rows: list[dict], *, stream: dict,
                 submission: str, sdk_dir: Path, extra_env: dict | None = None, timeout_s: float = 900.0) -> dict:
    """Return {"predictions": [...], "cpu_s": float, "seconds": float} for the given rows."""
    kind, key = stream["task"]["kind"], stream["dataset_key"]
    context = {"protocol": "contest.predict-context.v1", "dataset_key": key, "task": kind,
               "artifact": descriptor, "artifact_id": artifact_id}
    first = str(descriptor["checkpoint_paths"][0])
    env = child_env({
        "PYTHONPATH": os.pathsep.join([str(sdk_dir), str(ROOT)]),
        "CONTEST_SUBMISSION": submission, "CONTEST_SIM_SDK": str(sdk_dir), "CONTEST_SIM_MODEL": str(model_dir),
        "CONTEST_ARTIFACT_PATH": str(Path(model_dir) / first), "CONTEST_DATASET_KEY": key, "CONTEST_TASK": kind,
        "CONTEST_PREDICTION_CONTEXT": json.dumps(context, separators=(",", ":")),
        **(extra_env or {})}, threads=1)
    lines = [json.dumps({"task": kind, "inputs": r["inputs"]}, separators=(",", ":"), allow_nan=False) + "\n"
             for r in rows]
    started = time.monotonic()
    proc = subprocess.Popen([sys.executable, str(ENTRY), "predict"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, text=True, encoding="utf-8", bufsize=1)
    out_q: queue.Queue = queue.Queue()
    err_chunks: list[str] = []

    def pump_out():
        for line in proc.stdout:
            out_q.put(line)
        out_q.put(None)

    threading.Thread(target=pump_out, daemon=True).start()
    threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True).start()
    predictions: list = []

    def take() -> str:
        left = timeout_s - (time.monotonic() - started)
        try:
            item = out_q.get(timeout=max(left, 0.1))
        except queue.Empty:
            raise MeasureError("prediction process timed out") from None
        if item is None:
            raise MeasureError("prediction process closed its output early: " + "".join(err_chunks)[-400:])
        return item

    meter = CpuMeter(proc.pid)
    with meter:
        try:
            head = min(LOCKSTEP_ROWS, len(lines))
            for line in lines[:head]:
                proc.stdin.write(line)
                proc.stdin.flush()
                predictions.append(_parse(kind, take()))

            def feed():
                try:
                    for line in lines[head:]:
                        proc.stdin.write(line)
                    proc.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass

            if len(lines) > head:
                threading.Thread(target=feed, daemon=True).start()
                for _ in range(len(lines) - head):
                    predictions.append(_parse(kind, take()))
            else:
                proc.stdin.close()
            proc.wait(timeout=60)
        except Exception:
            proc.kill()
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
    if proc.returncode != 0:
        raise MeasureError(f"prediction process exit code {proc.returncode}: " + "".join(err_chunks)[-400:])
    return {"predictions": predictions, "cpu_s": meter.seconds, "seconds": time.monotonic() - started}


def measure_file(model_dir: Path, descriptor: dict, artifact_id: str, rows_path: Path, *, stream: dict,
                 submission: str, sdk_dir: Path, origin: dict | None = None, current_stage: int | None = None,
                 extra_env: dict | None = None) -> dict:
    """Measure one artifact on a JSONL file of rows with answers.

    With ``origin`` (validation row id -> arrival stage) the result also holds metrics on the rows released at
    ``current_stage`` ("new") and on the earlier rows ("old")."""
    rows = list(read_jsonl(rows_path))
    result = predict_rows(model_dir, descriptor, artifact_id, rows, stream=stream, submission=submission,
                          sdk_dir=sdk_dir, extra_env=extra_env)
    kind = stream["task"]["kind"]
    answers = [r["answer"] for r in rows]
    metrics = {"all": metrics_of(kind, answers, result["predictions"])}
    if origin is not None and current_stage is not None:
        new_mask = [origin.get(r["id"], 1) == current_stage and current_stage > 1 for r in rows]
        for name, wanted in (("new", True), ("old", False)):
            picked = [i for i, flag in enumerate(new_mask) if flag == wanted]
            metrics[name] = metrics_of(kind, [answers[i] for i in picked], [result["predictions"][i] for i in picked])
    metrics["cpu_s"] = result["cpu_s"]
    metrics["seconds"] = result["seconds"]
    return metrics


def primary(stream: dict, block: dict) -> float | None:
    """Primary metric value of a metrics block (None when the block holds no rows)."""
    return block.get(stream["task"]["metric"])
