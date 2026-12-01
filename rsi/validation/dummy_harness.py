"""Minimal test harness: plain continuation with the official baseline training code.

Each round it makes one model call (the protocol requires one), continues the parent checkpoint for a few
epochs with ``baselines.train.train_run`` and submits the result. With RSI_DUMMY_GATE=1 it keeps the parent
unless the candidate's public metric is better; by default it adopts every continuation, which is the
"plain continuation every round" control group.

Environment (set by the simulator): RSI_BASELINES_ROOT (directory that contains ``baselines/``),
RSI_PROFILE (profile JSON), RSI_DUMMY_EPOCHS, RSI_DUMMY_GATE, CONTEST_WORK (round work directory).
"""
import os
import sys
from pathlib import Path

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
_MODEL = {}


def _baselines():
    root = os.environ.get("RSI_BASELINES_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)


def train(rnd):
    _baselines()
    from baselines.train import train_run

    history = rnd.history()
    receipt = rnd.model([{"role": "user", "content": "Round %d of %s: confirm the plain continuation plan."
                          % (rnd.round_index, rnd.dataset_key)}], max_tokens=min(64, rnd.max_output_tokens),
                        temperature=0)
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    candidate = work / "candidate"
    epochs = int(os.environ.get("RSI_DUMMY_EPOCHS", "1"))
    train_run(os.environ["RSI_PROFILE"], rnd.data.train_path, rnd.data.validation_path, candidate,
              resume=rnd.parent.path("checkpoint.npz"), epochs=epochs, stage_id=rnd.stage_id or "stage")
    configuration = {"epochs": epochs, "model_call_id": receipt.call_id}
    submitted = rnd.submit_candidate(
        candidate, hypothesis="Continue the parent with the official training code.",
        change_summary="%d more epoch(s) of official continuation on the visible training rows." % epochs,
        configuration=configuration, seed=1,
        checkpoint_paths=["checkpoint.npz", "training.json", "history.jsonl"], code_paths=[],
        predict_argv=PREDICT_ARGV)
    selected = submitted["artifact_id"]
    reason = "Plain continuation adopted; model call %s." % receipt.call_id
    if os.environ.get("RSI_DUMMY_GATE") == "1":
        parent = (rnd.frame.get("current_validation") or {}).get("metrics", {})
        metric = rnd.task["metric"]
        new = submitted["summary"]["metrics"]
        better = (new[metric] > parent[metric]) if rnd.task["metric_direction"] == "higher" else (new[metric] < parent[metric])
        if not better:
            selected, reason = rnd.parent.artifact_id, "Candidate is not better on the public set; parent kept."
    rnd.finish(selected_artifact_id=selected, hypothesis="Continue the parent with the official training code.",
               change_summary="Plain official continuation.", reason=reason, configuration=configuration, seed=1,
               history_ids=[item["id"] for item in history], model_call_ids=[receipt.call_id])


def predict(sample, model_dir):
    _baselines()
    from baselines.data import flatten
    from baselines.model import Model
    import numpy as np

    path = os.environ.get("CONTEST_ARTIFACT_PATH") or str(Path(model_dir) / "checkpoint.npz")
    if path not in _MODEL:
        _MODEL[path] = Model.load(path)
    model = _MODEL[path]
    paths, values = flatten(sample.inputs)
    if paths != model.meta["paths"]:
        raise ValueError("prediction feature schema differs from the checkpoint")
    out = model.predict(np.asarray([values], dtype=np.float64))[0]
    if model.meta["task"] == "regression":
        return {"value": float(out)}
    return [{"label": label, "score": float(score)} for label, score in zip(model.meta["classes"], out)]
