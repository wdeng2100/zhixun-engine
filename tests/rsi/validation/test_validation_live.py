"""Live-model script: spend cap, key secrecy, call log. A fake transport stands in for the network."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import rsi_llm_live as live  # noqa: E402

KEY = "sk-test-SECRET-0123456789"


class FakeTransport:
    def __init__(self, prompt_tokens=1000, completion_tokens=100, fail=False, leak=False):
        self.sent, self.p, self.c, self.fail, self.leak = [], prompt_tokens, completion_tokens, fail, leak

    def send(self, body):
        self.sent.append(body)
        if self.fail:
            raise RuntimeError(f"HTTP 401 for Bearer {KEY}" if self.leak else "HTTP 504")
        return {"choices": [{"message": {"role": "assistant", "content": "reply"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": self.p, "completion_tokens": self.c}}


def make(tmp_path, transport, **kw):
    return live.LiveLLM(transport, ledger_path=tmp_path / "ledger.json", log_path=tmp_path / "log.jsonl", secret=KEY, **kw)


MESSAGES = [{"role": "user", "content": "hello"}]


def test_thinking_off_temperature_zero_and_usage_recorded(tmp_path):
    transport = FakeTransport()
    client = make(tmp_path, transport, price_in=1.0, price_out=2.0)
    reply = client(MESSAGES, {"max_tokens": 64})
    assert transport.sent[0]["enable_thinking"] is False and transport.sent[0]["temperature"] == 0
    assert reply["usage"]["prompt_tokens"] == 1000
    line = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(line) == {"call", "status", "prompt_tokens", "completion_tokens", "cost_yuan", "cumulative_yuan", "seconds"}
    assert line["cost_yuan"] == pytest.approx((1000 * 1.0 + 100 * 2.0) / 1e6)


def test_spend_cap_stops_calls_before_they_are_sent(tmp_path):
    transport = FakeTransport(prompt_tokens=1_000_000, completion_tokens=0)
    client = make(tmp_path, transport, cap_yuan=20.0, price_in=8.0, price_out=8.0)
    client(MESSAGES, {"max_tokens": 8})                       # 8 yuan
    client(MESSAGES, {"max_tokens": 8})                       # 16 yuan
    with pytest.raises(live.SpendLimitReached):               # 24 yuan would pass the cap only after the call
        for _ in range(3):
            client(MESSAGES, {"max_tokens": 8})
    assert client.ledger.spent >= 16.0
    sent_before = len(transport.sent)
    with pytest.raises(live.SpendLimitReached):
        client(MESSAGES, {"max_tokens": 8})
    assert len(transport.sent) == sent_before                 # refused locally, nothing sent
    assert live.SpendLimitReached.fatal is True


def test_worst_case_cost_is_checked_before_sending(tmp_path):
    transport = FakeTransport()
    client = make(tmp_path, transport, cap_yuan=0.001, price_in=1.0, price_out=1000.0)
    with pytest.raises(live.SpendLimitReached):
        client(MESSAGES, {"max_tokens": 4096})
    assert transport.sent == []


def test_ledger_persists_across_sessions(tmp_path):
    first = make(tmp_path, FakeTransport(), price_in=10.0, price_out=10.0)
    first(MESSAGES, {})
    second = make(tmp_path, FakeTransport(), price_in=10.0, price_out=10.0)
    assert second.ledger.spent == pytest.approx(first.ledger.spent) and second.ledger.calls == 1


def test_call_limit(tmp_path):
    client = make(tmp_path, FakeTransport(), max_calls=1)
    client(MESSAGES, {})
    with pytest.raises(live.SpendLimitReached):
        client(MESSAGES, {})


def test_key_never_appears_in_errors_logs_ledger_or_repr(tmp_path, capsys):
    transport = FakeTransport(fail=True, leak=True)
    client = make(tmp_path, transport)
    with pytest.raises(RuntimeError) as caught:
        client(MESSAGES, {})
    assert KEY not in str(caught.value)
    http = live.HttpTransport("https://example.invalid/v1", KEY)
    assert KEY not in repr(http) and KEY not in str(vars(client.ledger))
    for name in ("log.jsonl", "ledger.json"):
        path = tmp_path / name
        if path.exists():
            assert KEY not in path.read_text(encoding="utf-8")
    assert KEY not in capsys.readouterr().out + capsys.readouterr().err
    assert live.scrub(f"x {KEY} y", KEY) == "x *** y"


def test_http_transport_scrubs_the_key_from_failures(monkeypatch):
    import httpx

    def boom(*args, **kwargs):
        raise httpx.ConnectError(f"cannot reach host with {KEY}")
    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(RuntimeError) as caught:
        live.HttpTransport("https://example.invalid/v1", KEY).send({"model": "m"})
    assert KEY not in str(caught.value) and KEY not in repr(caught.value.__cause__)


def test_key_is_read_from_the_environment_only(tmp_path):
    parser_args = type("A", (), dict(base_url=None, timeout=5.0, price_in=None, price_out=None, model="m", cap_yuan=20.0,
                                     ledger=str(tmp_path / "l.json"), log=str(tmp_path / "g.log"), max_calls=3))()
    with pytest.raises(live.MissingKey):
        live.build_live(parser_args, environ={})
    client = live.build_live(parser_args, environ={"PYTRIO_API_KEY": KEY})
    assert client.secret == KEY and KEY not in repr(client.transport)
    assert client.ledger.cap == 20.0


def test_run_stops_when_cap_is_hit_inside_the_simulator(twin_stream, tmp_path):
    from rsi.validation import run
    client = make(tmp_path, FakeTransport(prompt_tokens=10_000_000, completion_tokens=0), cap_yuan=20.0, price_in=1.5, price_out=1.5)
    with pytest.raises(live.SpendLimitReached):
        run("rsi.validation.static_harness", twin_stream, client, rounds=4, run_dir=tmp_path / "run")
    assert client.ledger.spent <= 20.0 + 15.0


def test_simulator_accepts_the_live_client_as_llm(twin_stream, tmp_path):
    from rsi.validation import run
    client = make(tmp_path, FakeTransport(), price_in=0.1, price_out=0.1)
    result = run("rsi.validation.static_harness", twin_stream, client, rounds=2, run_dir=tmp_path / "run2")
    assert result["llm"] == "live" and result["resources"]["model_calls"] == 2
    assert result["resources"]["prompt_tokens"] == 2000
