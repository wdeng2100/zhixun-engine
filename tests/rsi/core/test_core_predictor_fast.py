"""Predictor with the cached Flattener: same outputs as the per-row reference flatten, same schema errors."""
import copy
import json

import numpy as np
import pytest

from core_helpers import OFFICIAL, PACKAGES
from rsi.core import forward
from rsi.core.data import flatten
from rsi.core.predictor import Predictor


def _reference(pred: Predictor, inputs: dict):
    """predict_inputs as it was before the cache: per-row `flatten`."""
    paths, values = flatten(inputs)
    assert paths == pred.meta["paths"]
    return forward.predict(pred.state, np.asarray([values], dtype=np.float64))[0]


def _inputs(package: str, limit=None):
    out = []
    with (OFFICIAL / package / "public" / "validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                out.append(json.loads(line)["inputs"])
            if limit and len(out) >= limit:
                break
    return out


@pytest.mark.parametrize("package", PACKAGES)
def test_cached_flattener_predictions_bit_identical(package):
    pred = Predictor(OFFICIAL / package)
    rows = _inputs(package)
    assert rows
    for inputs in rows:
        new = pred.predict_inputs(inputs)
        raw = _reference(pred, inputs)
        if pred.meta["task"] == "regression":
            assert new == {"value": float(raw)}
        else:
            scores = np.clip(np.asarray(raw, dtype=np.float64), 0.0, 1.0)
            top = np.flatnonzero(scores == scores.max())
            for index in top[1:]:
                scores[index] = np.nextafter(scores[index], -np.inf)
            assert new == [{"label": l, "score": float(s)} for l, s in zip(pred.meta["classes"], scores)]


@pytest.mark.parametrize("package", PACKAGES)
def test_schema_mismatch_still_raises(package):
    pred = Predictor(OFFICIAL / package)
    good = _inputs(package, 1)[0]
    pred.predict_inputs(good)  # warm the structure cache first
    bad = copy.deepcopy(good)
    bad["unexpected_extra_feature"] = 1.0
    with pytest.raises(ValueError):
        pred.predict_inputs(bad)
    with pytest.raises(ValueError):
        pred.predict_inputs({})
    # the failed rows leave the cache usable
    assert pred.predict_inputs(good) == Predictor(OFFICIAL / package).predict_inputs(good)
