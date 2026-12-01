"""Second hardening round: classification exit of the Predictor, strict booleans, bounded tool child output."""
import json
import tracemalloc

import numpy as np
import pytest

from core_helpers import OFFICIAL, rows
from rsi.core.predictor import Predictor


def _legal(scores_out):
    scores = np.array([item["score"] for item in scores_out], dtype=np.float64)
    assert np.all(np.isfinite(scores)) and np.all(scores >= 0.0) and np.all(scores <= 1.0)
    assert int(np.sum(scores == scores.max())) == 1
    return scores


def _inputs(package, n):
    out = []
    with (OFFICIAL / package / "public" / "validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                out.append(json.loads(line)["inputs"])
            if len(out) >= n:
                break
    return out


@pytest.mark.parametrize("raw", ["neg_inf", "zeros", "one_pos_inf", "nan"])
def test_classification_exit_is_legal_for_broken_scores(raw):
    pred = Predictor(OFFICIAL / "A")
    k = len(pred.meta["classes"])
    values = {"neg_inf": np.full(k, -np.inf), "zeros": np.zeros(k),
              "one_pos_inf": np.r_[np.inf, np.zeros(k - 1)], "nan": np.r_[np.nan, np.full(k - 1, 0.2)]}[raw]
    pred.predict_x = lambda x: values[None, :]
    inputs = _inputs("A", 1)[0]
    scores = _legal(pred.predict_inputs(inputs))
    assert pred.fallbacks == 1 and abs(scores.max() - 1.0 / k) < 1e-12


def test_classification_exit_unchanged_for_normal_probabilities():
    pred = Predictor(OFFICIAL / "A")
    from rsi.core import forward
    from rsi.core.data import flatten
    for inputs in _inputs("A", 300):
        got = np.array([item["score"] for item in pred.predict_inputs(inputs)])
        _, values = flatten(inputs)
        ref = np.clip(forward.predict(pred.state, np.asarray([values], dtype=np.float64))[0], 0.0, 1.0)
        top = np.flatnonzero(ref == ref.max())
        for index in top[1:]:
            ref[index] = np.nextafter(ref[index], -np.inf)
        assert np.array_equal(got, ref)
    assert pred.fallbacks == 0


def test_boolean_parameters_are_parsed_strictly():
    from rsi.tools.base import P, resolve_params
    spec = {"flag": P("bool", [False, True], True)}
    for given, used in ((False, False), (True, True), ("false", False), ("False", False), ("0", False), ("", False),
                        ("no", False), ("true", True), ("YES", True), ("1", True), (np.bool_(False), False)):
        values, clipped = resolve_params(spec, {"flag": given})
        assert values["flag"] is used and "flag" not in clipped, given
    for bad in ("maybe", "flase", 2, 0.0, [True]):
        values, clipped = resolve_params(spec, {"flag": bad})
        assert values["flag"] is True and clipped["flag"] == {"given": bad, "used": True}, bad


def test_tool_child_output_is_bounded(tmp_path):
    from rsi.strategy.newtool import ToolLimits, run_tool
    code = ("def train_tool(parent, train, api):\n"
            "    line = 'x' * 1000\n"
            "    for i in range(52000):\n"
            "        print(line)\n"
            "    raise ValueError('boom after printing')\n")
    data = rows("C", "train", limit=200)
    tracemalloc.start()
    outcome = run_tool(code, "printer", OFFICIAL / "C", data, tmp_path, ToolLimits(timeout_s=120.0))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert not outcome.ok and outcome.stage == "run"
    assert "boom after printing" in outcome.problems[0] and len(outcome.stderr) <= 2000
    assert peak < 20 * 1024 * 1024            # about 52 MB were printed; none of it is held by the parent


def test_tool_child_stops_when_the_memory_limit_cannot_be_set(tmp_path):
    """The memory block of the child script: a resource module whose setrlimit fails makes the child exit with an
    error (the optional tool then fails), while a platform without the module keeps running."""
    import importlib.util
    import subprocess
    import sys
    from rsi.strategy.newtool import CHILD
    if importlib.util.find_spec("resource") is not None:
        pytest.skip("the platform's own resource module is found before a stand-in")
    head = CHILD.split("import numpy as np", 1)[0] + "print('limit block passed')\n"
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "resource.py").write_text("RLIMIT_AS = 9\ndef setrlimit(kind, limits):\n    raise OSError('refused')\n",
                                      encoding="utf-8")
    config = json.dumps({"sys_path": [str(fake)], "memory_mb": 1024})
    failed = subprocess.run([sys.executable, "-I", "-c", head, config], capture_output=True, text=True)
    assert failed.returncode != 0 and "MemoryLimitError" in failed.stderr and "limit block passed" not in failed.stdout
    plain = subprocess.run([sys.executable, "-I", "-c", head, json.dumps({"sys_path": [], "memory_mb": 1024})],
                           capture_output=True, text=True)
    assert plain.returncode == 0 and "limit block passed" in plain.stdout       # no resource module: runs on
