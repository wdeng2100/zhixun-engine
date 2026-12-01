import shutil
from pathlib import Path

import numpy as np
import pytest

from rsi.strategy.newtool import ToolLimits, run_tool, static_check

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "data" / "raw" / "official_1_0_4" / "B"

GOOD = '''
def train_tool(parent, train, api):
    plan = api.TrainPlan(tool="new_tool", params={"epochs": 1}, epochs=1)
    return api.train(parent, train, plan)
'''


def test_static_check_rejects_unsafe_code():
    assert static_check(GOOD) == []
    bad = "import os\ndef train_tool(parent, train, api):\n    return open('x').read()\n"
    problems = static_check(bad)
    assert "import not allowed: os" in problems and "name not allowed: open" in problems
    assert "missing def train_tool(parent, train, api)" in static_check("x = 1")
    assert any("longer" in p for p in static_check(GOOD, ToolLimits(max_chars=10)))
    assert any("dunder" in p for p in static_check(GOOD + "\ny = (1).__class__\n"))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    from rsi.core import load_model, load_rows, task_info
    folder = tmp_path_factory.mktemp("parent")
    shutil.copyfile(PACK / "checkpoint.npz", folder / "checkpoint.npz")
    parent = load_model(folder)
    task = task_info({"task": "regression", "metric": "rmse"}, parent.meta)
    train = load_rows(PACK / "public" / "train.jsonl", task, "train")
    from rsi.strategy.backend import subset
    keep = np.zeros(len(train.y), bool)
    keep[::40] = True
    return folder, subset(train, keep)


def test_run_tool_in_child_passes_checks(small, tmp_path):
    folder, train = small
    outcome = run_tool(GOOD, "one_epoch", folder, train, tmp_path, ToolLimits(timeout_s=120))
    assert outcome.ok, outcome.problems
    assert (Path(outcome.out_dir) / "checkpoint.npz").is_file()


def test_run_tool_time_limit_and_failure(small, tmp_path):
    folder, train = small
    loop = "def train_tool(parent, train, api):\n    while True:\n        pass\n"
    outcome = run_tool(loop, "loop", folder, train, tmp_path, ToolLimits(timeout_s=3))
    assert not outcome.ok and outcome.stage == "run" and "time limit" in outcome.problems[0]
    same = "def train_tool(parent, train, api):\n    return parent\n"
    outcome = run_tool(same, "noop", folder, train, tmp_path, ToolLimits(timeout_s=60))
    assert not outcome.ok and outcome.stage == "run"
