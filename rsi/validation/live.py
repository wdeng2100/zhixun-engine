"""Live model client of the simulator host: PyTRiO's OpenAI-compatible API with a spend cap.

Used by scripts/rsi_llm_live.py (harness in host processes) and scripts/rsi_image_live.py (harness in
containers of the submitted image). In both cases the client runs in the host process only: the harness
reaches the model through the SDK's model frames, never with the key.

Guarantees (tested with a fake transport in tests/rsi/validation/test_validation_live.py):

* the key is read from the environment only and never printed, logged, stored in the ledger or put into an
  exception message (any occurrence in text is replaced by ``***``);
* a persistent spend ledger accumulates the estimated cost of every call; a call is refused before it is sent
  when the cumulative spend plus the worst-case cost of this call would pass the cap (default 20 yuan),
  and the run stops with ``SpendLimitReached``;
* the log holds call number, token usage, estimated cost and seconds only: no prompts, no replies, no key;
* thinking is switched off and temperature is 0 by default (requirement R9).

Prices are per million tokens in yuan. The defaults are deliberately high placeholders; set the real PyTRiO
price list with --price-in/--price-out or RSI_LLM_PRICE_IN/RSI_LLM_PRICE_OUT before a real run.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .common import read_json, resolve, write_json
from .simulator import estimate_tokens

DEFAULT_BASE_URL = "https://pytrio.com/api/openai/v1"
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
KEY_VARIABLE = "PYTRIO_API_KEY"
DEFAULT_CAP_YUAN = 20.0
DEFAULT_PRICE_IN = 4.0     # placeholder, yuan per million prompt tokens
DEFAULT_PRICE_OUT = 12.0   # placeholder, yuan per million completion tokens
DEFAULT_LEDGER = "data/raw/rsi_runs/llm_ledger.json"
DEFAULT_LOG = "data/raw/rsi_runs/llm_live.log"


class SpendLimitReached(RuntimeError):
    """The cumulative spend would pass the cap; no further call is made."""

    fatal = True   # the simulator stops the whole run instead of failing one round


class MissingKey(RuntimeError):
    pass


def scrub(text: str, secret: str | None) -> str:
    """Remove every occurrence of the secret from a message."""
    return text if not secret else text.replace(secret, "***")


class HttpTransport:
    """POST /chat/completions with httpx. The key lives only in this object and in the request header."""

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 120.0):
        self.base_url, self._key, self.timeout_s = base_url.rstrip("/"), api_key, timeout_s

    def __repr__(self) -> str:  # the key must not leak through repr, logging or tracebacks
        return f"HttpTransport(base_url={self.base_url!r}, key=***)"

    def send(self, body: dict) -> dict:
        import httpx

        try:
            reply = httpx.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout_s,
                               headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
            reply.raise_for_status()
            return reply.json()
        except Exception as error:
            raise RuntimeError(scrub(f"{type(error).__name__}: {error}", self._key)) from None


class Ledger:
    """Persistent cumulative spend (yuan) and call count, safe against concurrent threads of one process."""

    def __init__(self, path: Path, cap_yuan: float):
        self.path, self.cap = Path(path), float(cap_yuan)
        self._lock = threading.Lock()
        data = read_json(self.path) if self.path.is_file() else {}
        self.spent = float(data.get("spent_yuan", 0.0))
        self.calls = int(data.get("calls", 0))

    def check(self, worst_case: float) -> None:
        if self.spent >= self.cap or self.spent + worst_case > self.cap:
            raise SpendLimitReached(f"spend {self.spent:.4f} + worst case {worst_case:.4f} would pass the cap {self.cap:.2f} yuan")

    def add(self, cost: float) -> int:
        with self._lock:
            self.spent += cost
            self.calls += 1
            write_json(self.path, {"spent_yuan": round(self.spent, 6), "calls": self.calls, "cap_yuan": self.cap})
            return self.calls


class LiveLLM:
    """Callable ``(messages, options) -> response`` usable as the simulator's ``llm`` argument."""

    name = "live"

    def __init__(self, transport, *, model: str = DEFAULT_MODEL, cap_yuan: float = DEFAULT_CAP_YUAN,
                 price_in: float = DEFAULT_PRICE_IN, price_out: float = DEFAULT_PRICE_OUT,
                 ledger_path: str | Path = DEFAULT_LEDGER, log_path: str | Path = DEFAULT_LOG, max_calls: int = 300,
                 secret: str | None = None):
        self.transport, self.model, self.secret = transport, model, secret
        self.price_in, self.price_out, self.max_calls = price_in, price_out, max_calls
        self.ledger = Ledger(resolve(ledger_path), cap_yuan)
        self.log_path = resolve(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_calls = 0

    def _log(self, row: dict) -> None:
        with self.log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000

    def __call__(self, messages: list, options: dict) -> dict:
        if self.session_calls >= self.max_calls:
            raise SpendLimitReached(f"call limit {self.max_calls} reached")
        max_tokens = int(options.get("max_tokens") or 512)
        prompt_estimate = sum(estimate_tokens(m["content"]) for m in messages if isinstance(m.get("content"), str))
        self.ledger.check(self.cost(prompt_estimate, max_tokens))          # worst case, before anything is sent
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": options.get("temperature", 0), "enable_thinking": options.get("enable_thinking", False)}
        started = time.monotonic()
        number = self.ledger.calls + 1
        try:
            response = self.transport.send(body)
        except Exception as error:
            self._log({"call": number, "status": "error", "seconds": round(time.monotonic() - started, 2),
                       "error_type": type(error).__name__})
            raise RuntimeError(scrub(str(error), self.secret)) from None
        usage = response.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or prompt_estimate)
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(
            (response.get("choices") or [{}])[0].get("message", {}).get("content") or ""))
        cost = self.cost(prompt_tokens, completion_tokens)
        number = self.ledger.add(cost)
        self.session_calls += 1
        self._log({"call": number, "status": "ok", "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                   "cost_yuan": round(cost, 6), "cumulative_yuan": round(self.ledger.spent, 6),
                   "seconds": round(time.monotonic() - started, 2)})
        response.setdefault("usage", {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                      "total_tokens": prompt_tokens + completion_tokens})
        return response


def build_live(args, environ=None) -> LiveLLM:
    """Create the live client from arguments and environment variables (key from the environment only)."""
    environ = os.environ if environ is None else environ
    key = environ.get(KEY_VARIABLE)
    if not key:
        raise MissingKey(f"set {KEY_VARIABLE} in the local terminal first; the key is never read from files")
    transport = HttpTransport(args.base_url or environ.get("PYTRIO_BASE_URL") or DEFAULT_BASE_URL, key, args.timeout)
    price_in = args.price_in if args.price_in is not None else float(environ.get("RSI_LLM_PRICE_IN", DEFAULT_PRICE_IN))
    price_out = args.price_out if args.price_out is not None else float(environ.get("RSI_LLM_PRICE_OUT", DEFAULT_PRICE_OUT))
    return LiveLLM(transport, model=args.model, cap_yuan=args.cap_yuan, price_in=price_in, price_out=price_out,
                   ledger_path=args.ledger, log_path=args.log, max_calls=args.max_calls, secret=key)


def add_live_arguments(parser) -> None:
    """Command-line options of the live client (model, endpoint, cap, prices, call limit, ledger, log)."""
    parser.add_argument("--model", default=os.environ.get("RSI_LLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base-url")
    parser.add_argument("--cap-yuan", type=float, default=DEFAULT_CAP_YUAN)
    parser.add_argument("--price-in", type=float)
    parser.add_argument("--price-out", type=float)
    parser.add_argument("--max-calls", type=int, default=300)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--ledger", default=DEFAULT_LEDGER)
    parser.add_argument("--log", default=DEFAULT_LOG)
