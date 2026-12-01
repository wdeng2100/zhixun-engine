"""Prediction from a model directory (checkpoint.npz + optional extension.npz). NumPy only, no torch."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import forward
from .checkpoint import load_model
from .data import Flattener
from .types import TaskInfo


class Predictor:
    def __init__(self, model_dir):
        self.state = load_model(Path(model_dir))
        self.meta = self.state.meta
        self._flatten = Flattener()
        self.fallbacks = 0          # samples whose output had to be replaced (stderr says which kind)

    def predict_x(self, x: np.ndarray) -> np.ndarray:
        """Regression: original unit, nonnegative. Classification: probabilities (n, k)."""
        return forward.predict(self.state, np.asarray(x, dtype=np.float64))

    def predict_inputs(self, inputs: dict, task: TaskInfo | None = None):
        """Protocol output for one sample's `inputs`.

        Classification: [{"label", "score"}] in checkpoint class order, scores in [0, 1]; when several
        classes share the top score, the lowest class index keeps it and the others are lowered by one
        ULP so the maximum is unique. Regression: {"value": finite nonnegative float}.
        """
        paths, values = self._flatten(inputs)
        if paths != self.meta["paths"]:
            raise ValueError("prediction feature schema differs from checkpoint")
        if task is not None and task.kind != self.meta["task"]:
            raise ValueError("prediction task mismatch")
        x = np.asarray([values], dtype=np.float64)
        output = self.predict_x(x)[0]
        if self.meta["task"] == "regression":
            value = float(output)
            if not np.isfinite(value) or value < 0:
                value = self._regression_fallback(x)
            return {"value": value}
        raw = np.asarray(output, dtype=np.float64)
        # Finiteness is checked on the raw scores (+-inf would survive a clip as 0 or 1), and the clipped scores need
        # a positive maximum: ties are then broken below a positive top score, so every score stays inside [0, 1].
        scores = np.clip(raw, 0.0, 1.0) if np.all(np.isfinite(raw)) else None
        if scores is None or not scores.max() > 0.0:
            scores = self._class_fallback()
        top = np.flatnonzero(scores == scores.max())
        for index in top[1:]:
            scores[index] = np.nextafter(scores[index], -np.inf)
        return [{"label": label, "score": float(score)} for label, score in zip(self.meta["classes"], scores)]

    # A single sample's numeric problem must not end the platform's prediction process: the protocol output stays
    # legal and the replacement is counted and written to stderr. Local candidates with such outputs are not
    # qualified in the first place (rsi.strategy.race.measure, nonfinite_rows).
    def _note(self, what: str) -> None:
        self.fallbacks += 1
        print(f"[rsi] prediction fallback: {what}", file=sys.stderr, flush=True)

    def _class_fallback(self) -> np.ndarray:
        """Uniform scores on the classes the model may predict (with a stored class mask only on the unmasked ones)."""
        k = len(self.meta["classes"])
        allowed = np.ones(k, dtype=bool)
        ext = self.state.extension
        spec = ((ext or {}).get("spec") or {}).get("view") or {}
        if spec.get("prior") and ext["fixed"].get("view_prior") is not None:
            prior = np.asarray(ext["fixed"]["view_prior"], dtype=np.float64)
            if prior.shape == (k,) and np.any(prior > 0):
                allowed = prior > 0
        self._note("non-finite class scores; uniform on the allowed classes")
        return allowed.astype(np.float64) / allowed.sum()

    def _regression_fallback(self, x: np.ndarray) -> float:
        """The trunk network's prediction without extension (clipped at 0), or 0 when that is not finite either."""
        value = float("nan")
        if self.state.extension is not None:
            from .checkpoint import clone_state
            trunk = clone_state(self.state)
            trunk.extension = None
            try:
                value = float(forward.predict(trunk, x)[0])
            except (ValueError, FloatingPointError):
                value = float("nan")
        value = max(0.0, value) if np.isfinite(value) else 0.0
        self._note(f"non-finite or negative regression prediction; {'trunk network' if value else 'zero'}")
        return value
