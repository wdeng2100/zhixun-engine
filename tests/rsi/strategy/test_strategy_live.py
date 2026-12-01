"""Real-model readiness with a fake transport: no network, no key, no spending."""
import importlib.util
import json
from pathlib import Path

import pytest

from rsi.strategy import Notebook
from rsi.strategy.llm import as_model_fn, mock_reply, plan_experiments
from strategy_fakes import FakeTool

ROOT = Path(__file__).resolve().parents[3]
REPORT = {"task": "regression", "metric": "rmse", "stage": 1, "rows": {}, "evidence": "strong", "tier": "jump",
          "drift_ratio": 2.5, "flags": ["new_device"], "parent": {}}
TOOLS = {"plain": FakeTool("plain"), "branch": FakeTool("branch", ["new_device"])}


def live_module():
    spec = importlib.util.spec_from_file_location("rsi_llm_live", ROOT / "scripts" / "rsi_llm_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTransport:
    def __init__(self, replies=None, finish="stop"):
        self.bodies, self.replies, self.finish = [], list(replies or []), finish

    def send(self, body):
        self.bodies.append(json.loads(json.dumps(body)))
        text = self.replies.pop(0) if self.replies else mock_reply(body["messages"])
        return {"id": f"fake-{len(self.bodies)}", "choices": [{"message": {"role": "assistant", "content": text},
                "finish_reason": self.finish}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


@pytest.fixture()
def live(tmp_path):
    module = live_module()

    def make(transport):
        return module.LiveLLM(transport, cap_yuan=1.0, price_in=1.0, price_out=1.0,
                              ledger_path=tmp_path / "ledger.json", log_path=tmp_path / "live.log")
    return make


def test_live_llm_receives_thinking_off_temperature_zero(live):
    transport = FakeTransport()
    model_fn = as_model_fn(live(transport))
    plan = plan_experiments(model_fn, REPORT, Notebook(), TOOLS, max_output_tokens=300)
    body = transport.bodies[0]
    assert body["enable_thinking"] is False and body["temperature"] == 0 and body["max_tokens"] == 300
    assert body["model"] == "Qwen/Qwen3.8-27B" and plan["source"] == "model"
    assert plan["experiments"] == [{"tool": "branch", "params": {}}] and plan["call"]["call_id"] == "fake-1"


def test_live_reply_variants(live):
    think = '<think>short</think>\n```json\n{"hypothesis":"h","experiments":[{"tool":"branch"}]}\n```'
    cut = '{"hypothesis":"h","experiments":[{"tool":"bra'
    model_fn = as_model_fn(live(FakeTransport([think, cut], finish="length")))
    assert plan_experiments(model_fn, REPORT, Notebook(), TOOLS)["source"] == "model"
    assert plan_experiments(model_fn, REPORT, Notebook(), TOOLS)["source"] == "default"


def test_simulator_round_through_live_client(tmp_path, live):
    """One B round in a new harness process, the host answering through LiveLLM with a fake transport."""
    from rsi.validation.simulator import run
    from rsi.validation.streams import build_stream
    transport = FakeTransport()
    stream = build_stream("official_B", root=tmp_path / "streams")
    res = run("rsi.harness.submission", stream, live(transport), rounds=1, run_dir=tmp_path / "run", label="live")
    assert res["rounds_failed"] == []
    from rsi.strategy import backend
    production = backend.thresholds(ROOT / "configs" / "rsi" / "thresholds.json")     # the harness process reads this file
    calls = 2 if production.get("choose_call", True) else 1               # plan, and choose when the threshold keeps it
    assert len(transport.bodies) == calls and all(b["enable_thinking"] is False for b in transport.bodies)
    assert all(b["max_tokens"] <= 512 for b in transport.bodies)
    assert not any("PYTRIO" in json.dumps(b) for b in transport.bodies)
