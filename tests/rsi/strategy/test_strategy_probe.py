"""scripts/rsi_newtool_probe.py with fake models: no network, no key, no spending."""
import importlib.util
import json
from pathlib import Path

from rsi.strategy.llm import ResponseReceipt, as_model_fn

ROOT = Path(__file__).resolve().parents[3]
GOOD = ("# name: probe_tool\n# hypothesis: weight new rows.\n```python\n"
        "def train_tool(parent, train, api):\n"
        "    w = api.np.where(train.new, 3.0, 1.0)\n"
        "    return api.train(parent, train, api.TrainPlan(tool='probe_tool', params={}, epochs=1, sample_weight=w))\n"
        "```")
CUT = "# name: cut_tool\n# hypothesis: h\n```python\ndef train_tool(parent, train, api):\n    w = api.np.where("
BAD = "# name: bad_tool\n# hypothesis: h\n```python\nimport os\ndef train_tool(parent, train, api):\n    return parent\n```"


def probe_module():
    spec = importlib.util.spec_from_file_location("rsi_newtool_probe", ROOT / "scripts" / "rsi_newtool_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTransport:
    def __init__(self, replies):
        self.replies, self.bodies = list(replies), []

    def send(self, body):
        self.bodies.append(body)
        text = self.replies.pop(0)
        finish = "length" if "```" not in text[text.find("```") + 3:] else "stop"
        return {"id": f"fake-{len(self.bodies)}", "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                "choices": [{"message": {"content": text}, "finish_reason": finish}]}


def test_probe_runs_parse_isolation_and_checks(tmp_path):
    probe = probe_module()
    live = probe.live_module()
    transport = FakeTransport([GOOD, CUT, BAD, BAD, BAD, GOOD])
    client = live.LiveLLM(transport, cap_yuan=1.0, price_in=1.0, price_out=1.0,
                          ledger_path=tmp_path / "ledger.json", log_path=tmp_path / "live.log")
    lines = []
    out = tmp_path / "probe.json"
    code = probe.main(["--source", "official_B", "--stage", "2", "--stream-root", str(tmp_path / "streams"),
                       "--out", str(out), "--timeout-s", "120", "--calls", "4"], model_fn=as_model_fn(client),
                      log=lines.append)
    assert code == 0
    records = json.loads(out.read_text(encoding="utf-8"))["records"]
    # Replies in order: GOOD | CUT | BAD -> repair BAD | BAD -> repair GOOD.
    assert [r["result"] for r in records] == ["passed first time", "still failing", "still failing",
                                              "passed after repair"]
    assert records[0]["stage"] == "done" and "repair" not in records[0]
    assert records[1]["stage"] == "parse" and "repair" not in records[1]          # cut replies are not repaired
    assert records[2]["stage"] == "static" and "import not allowed: os" in records[2]["problems"]
    assert records[2]["repair"]["stage"] == "static" and not records[2]["repair"]["ok"]
    assert records[3]["repair"]["ok"] and records[3]["repair"]["stage"] == "done"
    assert len(transport.bodies) == 6 and all(b["enable_thinking"] is False and b["temperature"] == 0
                                              and b["max_tokens"] == 512 for b in transport.bodies)
    assert json.loads(transport.bodies[3]["messages"][1]["content"])["step"] == "repair"
    assert json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))["calls"] == 6
    assert any(l.startswith("done: 4 tools; passed first time 1, passed after repair 1, still failing 2") for l in lines)


def test_probe_without_key_stops_before_any_call(monkeypatch, capsys):
    monkeypatch.delenv("PYTRIO_API_KEY", raising=False)
    lines = []
    assert probe_module().main(["--calls", "1"], log=lines.append) == 2
    assert "PYTRIO_API_KEY" in lines[0]
