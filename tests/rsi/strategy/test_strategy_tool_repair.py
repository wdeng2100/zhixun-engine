"""Model-written tools from the real 27B (probe and live A rounds 9-10): isolated run, error summary, repair."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from rsi.harness import submission
from rsi.strategy import backend as B
from rsi.strategy.llm import MockModel, parse_code
from rsi.strategy.newtool import ToolLimits, error_summary, run_tool
from test_strategy_harness import FakeRound, weak_state

ROOT = Path(__file__).resolve().parents[3]
PACK_A = ROOT / "data" / "raw" / "official_1_0_4" / "A"
TOOLS = json.loads((Path(__file__).parent / "fixtures" / "live_27b_tools.json").read_text(encoding="utf-8"))["replies"]
A_TASK = {"task": "classification", "metric": "macro_f1", "metric_direction": "higher"}


def code_of(key):
    item = TOOLS[key]
    return item["code"] if "code" in item else parse_code(item["reply"])["code"]


@pytest.fixture(scope="module")
def a_setup(tmp_path_factory):
    from rsi.core import load_model, load_rows, task_info
    folder = tmp_path_factory.mktemp("a_parent")
    shutil.copyfile(PACK_A / "checkpoint.npz", folder / "checkpoint.npz")
    parent = load_model(folder)
    task = task_info(A_TASK, parent.meta)
    train = load_rows(PACK_A / "public" / "train.jsonl", task, "train")
    train.new[-60:] = True
    return folder, train


@pytest.mark.parametrize("key,expected", [
    ("probe_drift_aware_focal", "done"),            # focal on classification: supported by the core now
    ("probe_confusion_pair_focal", "asymmetric"),   # asymmetric is regression only
    ("probe_regime_confusion_focal", "asymmetric"),
    ("A9", "asymmetric"),
    ("A10", "asymmetric"),
])
def test_real_tools_in_isolation(a_setup, tmp_path, key, expected):
    folder, train = a_setup
    outcome = run_tool(code_of(key), key.lower(), folder, train, tmp_path, ToolLimits(timeout_s=180))
    if expected == "done":
        assert outcome.ok and outcome.stage == "done", outcome.problems
    else:
        assert not outcome.ok and outcome.stage == "run"
        assert "'asymmetric' is not allowed for classification" in outcome.problems[0]
        assert outcome.problems[0].startswith("child failed: ValueError")   # the exception line, not a path


def test_error_summary_survives_non_utf8_paths():
    text = 'Traceback\n  File "new_tool.py", line 7, in train_tool\nValueError: bad\n'
    assert error_summary(text) == "ValueError: bad (line 7, in train_tool)"
    raw = ("  File \"D:\\\\\u7ade\u8d5b\\\\x.py\"\nValueError: x\n").encode("gbk")
    assert error_summary(raw.decode("utf-8", errors="replace")) == "ValueError: x"
    assert error_summary("") == "no error output"


REPAIRED = code_of("A9").replace("{'kind': 'asymmetric', 'over': 1.5, 'under': 1.0}", "{'kind': 'focal', 'gamma': 2.0}")


def a_round(work, model):
    return FakeRound(work, model, state_path=weak_state(work), round_index=9, pack=PACK_A, task=A_TASK, step=(2, 4))


@pytest.fixture()
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_WORKSPACE", str(tmp_path / "workspace"))
    th = dict(B.thresholds(), max_submit=4)
    monkeypatch.setattr(B, "thresholds", lambda path=None: dict(th))
    return tmp_path


def test_round_9_reply_is_repaired_and_races(work):
    """A round-9 reply fails in the child (asymmetric on classification); one repair call with the error summary
    fixes it; the round runs the decision table as usual."""
    model = MockModel(code=code_of("A9"), repair_code=REPAIRED)
    rnd = a_round(work, model)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert config["kind"] == "experiment"
    assert [c["step"] for c in config["calls"]] == ["plan", "code", "repair", "choose"]
    repair = config["new_tool"]["repair"]
    assert "'asymmetric' is not allowed for classification" in repair["first_error"]
    assert repair["outcome"]["ok"] and config["new_tool"]["outcome"]["ok"]
    request = json.loads(model.requests[2]["messages"][1]["content"])
    assert request["step"] == "repair" and "asymmetric" in request["error"] and "def train_tool" in request["code"]
    assert "focal" in request["losses"] and model.requests[2]["options"]["enable_thinking"] is False
    assert "new_mock_tool" in [r["name"] for r in config["results"]]


def test_round_10_reply_still_failing_after_repair_does_not_stop_the_round(work):
    model = MockModel(code=code_of("A10"), repair_code=code_of("A10"))
    rnd = a_round(work, model)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert config["kind"] == "experiment" and rnd.record["selected_artifact_id"]
    assert not config["new_tool"]["outcome"]["ok"] and not config["new_tool"]["repair"]["outcome"]["ok"]
    assert "new_mock_tool" in config["decision"]["disqualified"]
    assert [c["step"] for c in config["calls"]][:3] == ["plan", "code", "repair"]


def test_code_prompt_lists_losses_per_task():
    from rsi.strategy.llm import code_messages
    for task, present, absent in (("classification", "focal", "asymmetric"), ("regression", "asymmetric", "focal")):
        payload = json.loads(code_messages({"task": task, "flags": [], "metric": "m", "stage": 1, "rows": {},
                                            "evidence": "weak", "tier": "mild", "parent": {}}, [], 2600)[1]["content"])
        assert present in payload["losses"] and absent not in payload["losses"]
    full = {"task": "classification", "flags": [], "metric": "m", "stage": 1, "rows": {}, "evidence": "weak",
            "tier": "mild", "parent": {}}
    assert "class indices" in json.loads(code_messages(full, [], 2600)[1]["content"])["losses"]
