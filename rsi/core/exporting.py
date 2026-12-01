"""Write a candidate directory: checkpoint.npz, optional extension.npz, training.json, history.jsonl."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone

import numpy as np

from .checkpoint import (CHECKPOINT_NAME, EXTENSION_NAME, checkpoint_bytes, clone_state, digest_bytes,
                         extension_bytes, extension_parameter_count, validate_state)
from .types import ModelState, TrainPlan, Trained


def json_safe(value):
    """Convert numpy containers/scalars and dataclass-free structures into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _plan_record(plan: TrainPlan) -> dict:
    def weights(v):
        if v is None:
            return None
        v = np.asarray(v, dtype=np.float64)
        return {"count": int(v.size), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}

    branch = None
    if plan.branch is not None:
        branch = {k: json_safe(getattr(plan.branch, k)) for k in plan.branch.__dataclass_fields__}
    return {"tool": plan.tool, "params": json_safe(plan.params), "epochs": plan.epochs,
            "learning_rate": plan.learning_rate, "batch_size": plan.batch_size, "seed": plan.seed,
            "sample_weight": weights(plan.sample_weight), "class_weight": json_safe(plan.class_weight),
            "l2sp": plan.l2sp, "freeze": list(plan.freeze), "widen": plan.widen, "branch": branch,
            "calibration": plan.calibration, "loss": json_safe(plan.loss), "early_stop": json_safe(plan.early_stop),
            "post": json_safe(plan.post), "members": plan.members,
            # rsi-4 switches and choices (defaults: False, "constant", 0.05, "none", "validation", None)
            "own_adam_steps": bool(plan.own_adam_steps), "lr_schedule": plan.lr_schedule,
            "lr_floor": float(plan.lr_floor), "weight_average": plan.weight_average,
            "interpolate_select": next((item.get("select", "validation") for item in plan.post or []
                                        if item.get("op") == "interpolate"), None),
            "adaptive_share": json_safe((plan.params or {}).get("adaptive_share"))}


def _change(parent: ModelState, state: ModelState, plan: TrainPlan) -> str:
    parts = [f"{plan.tool}: steps {parent.meta['steps']}->{state.meta['steps']}"]
    if state.meta["hidden"] != parent.meta["hidden"]:
        parts.append(f"hidden {parent.meta['hidden']}->{state.meta['hidden']}")
    spec = (state.extension or {}).get("spec") or {}
    if spec.get("branch"):
        parts.append(f"branch hidden {spec['branch']['hidden']}")
    if spec.get("calibration"):
        parts.append("monotone calibration")
    return "; ".join(parts)[:500]


def export(trained: Trained, out_dir, *, parent: ModelState, plan: TrainPlan, inputs: dict,
           val_before: dict, val_after: dict) -> dict:
    """Write the candidate directory and return {"checkpoint_paths": [...], "digests": {...}}.

    `inputs` may carry train/validation descriptors (train_rows, validation_rows, train_sha256,
    validation_sha256, stage_id, ...); they are copied into training.json. All three dicts may be empty.
    The directory must be new or empty.
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError("output directory must be new or empty")
    state = clone_state(trained.state)
    validate_state(state)
    if state.meta["steps"] <= parent.meta["steps"]:
        raise ValueError("cumulative steps must increase over the parent")
    if not (np.array_equal(state.mean, parent.mean) and np.array_equal(state.scale, parent.scale)):
        raise ValueError("trunk normalization must stay identical to the parent")
    parent_digest = parent.digests.get(CHECKPOINT_NAME)
    ext_raw = extension_bytes(state) if state.extension is not None else None
    ext_digest = digest_bytes(ext_raw) if ext_raw is not None else None
    meta = copy.deepcopy(state.meta)
    meta["rsi"] = {"parent": parent_digest, "extension": ext_digest, "change": _change(parent, state, plan)}
    main_raw = checkpoint_bytes(state, meta)
    main_digest = digest_bytes(main_raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CHECKPOINT_NAME).write_bytes(main_raw)
    paths, digests = [CHECKPOINT_NAME], {CHECKPOINT_NAME: main_digest}
    if ext_raw is not None:
        (out_dir / EXTENSION_NAME).write_bytes(ext_raw)
        paths.append(EXTENSION_NAME)
        digests[EXTENSION_NAME] = ext_digest
    torch_module = sys.modules.get("torch")  # recorded only if training already loaded it
    torch_version = getattr(torch_module, "__version__", None)
    inputs = json_safe(inputs or {})
    # Callers pass the stage as "stage" (submission.py); "stage_id" is the older spelling.
    stage_id = inputs.get("stage", inputs.get("stage_id", "rsi"))
    # Effective training values: the shuffle seed is the plan seed, else the parent seed (members add their index);
    # threads follow training._threads (RSI_TORCH_THREADS clamped to [1, 2]).
    shuffle_seed = plan.seed if plan.seed is not None else parent.meta["seed"]
    try:
        threads_requested = int(os.environ.get("RSI_TORCH_THREADS", "1"))
    except ValueError:
        threads_requested = 1
    threads_effective = min(2, max(1, threads_requested))
    epoch_records = [r for r in trained.history if "epoch" in r]
    # Effective rate of this run (plan rate, else the metadata base rate); the metadata keeps the base rate.
    run_lr = float(plan.learning_rate) if plan.learning_rate is not None else meta["learning_rate"]
    report = {"format": "contest.cpu-baseline-report.v1", "profile": meta.get("profile"), "task": meta["task"],
              "purpose": "rsi_candidate", "device": "cpu",
              "cpu_threads_requested": threads_effective, "cpu_threads_effective": threads_effective,
              "cpu_threads_env": threads_requested,
              "numpy_version": np.__version__, "python_version": platform.python_version(),
              "machine": platform.machine(), "stage_id": stage_id, "stage": stage_id, "seed": meta["seed"],
              "parent_seed": parent.meta["seed"], "shuffle_seed": shuffle_seed,
              "parameter_count": meta["parameter_count"], "input_features": len(meta["paths"]),
              "train_rows": inputs.get("train_rows"), "validation_rows": inputs.get("validation_rows"),
              "train_sha256": inputs.get("train_sha256"), "validation_sha256": inputs.get("validation_sha256"),
              "parent_checkpoint_sha256": parent_digest, "checkpoint_sha256": main_digest,
              "initial_steps": parent.meta["steps"], "initial_epochs": parent.meta["epochs"],
              "final_steps": meta["steps"], "final_epochs": meta["epochs"],
              "training_seconds": float(trained.seconds), "learning_rate": run_lr,
              "batch_size": meta["batch_size"], "validation_before": json_safe(val_before or {}),
              "validation_after": json_safe(val_after or {}),
              "configuration": {"hidden": meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                                "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8,
                                "gradient_clip_norm": 5.0, "feature_clip": [-10.0, 10.0],
                                "normalization": "initial_training_mean_std",
                                "learning_rate": run_lr, "batch_size": meta["batch_size"],
                                "requested_epochs": plan.epochs, "classes": meta["classes"]},
              "created_at": datetime.now(timezone.utc).isoformat(),
              "rsi": {"tool": plan.tool, "plan": _plan_record(plan), "inputs": inputs,
                      "extension_sha256": ext_digest, "extension_spec": json_safe(state.extension["spec"]) if state.extension else None,
                      "extension_parameters": extension_parameter_count(state.extension),
                      "total_parameters": meta["parameter_count"] + extension_parameter_count(state.extension),
                      "steps_added": meta["steps"] - parent.meta["steps"], "torch_version": torch_version,
                      "change": meta["rsi"]["change"], "post": json_safe([r for r in trained.history if "post" in r or "note" in r])}}
    if plan.learning_rate is not None:
        report["rsi"]["base_learning_rate"] = meta["learning_rate"]
    for key in ("target_unit",):
        if key in meta:
            report[key] = meta[key]
    (out_dir / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                           encoding="utf-8")
    with (out_dir / "history.jsonl").open("w", encoding="utf-8") as stream:
        for record in epoch_records:
            line = {"stage_id": stage_id, "stage": stage_id, "seed": record.get("seed", meta["seed"]),
                    "epoch": record["epoch"], "step": record["step"], "loss": json_safe(record["loss"]),
                    "validation": json_safe(record.get("validation")),
                    "rsi": json_safe({k: v for k, v in record.items() if k not in ("epoch", "step", "loss", "validation", "seed")})}
            stream.write(json.dumps(line, allow_nan=False) + "\n")
    return {"checkpoint_paths": paths, "digests": digests}
