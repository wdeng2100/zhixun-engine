"""Model interaction: compact prompts, JSON parsing and validation, default experiments, mock model.

``model_fn`` is ``rnd.model`` (or a mock with the same call shape). Calls use temperature 0,
thinking disabled and ``max_tokens`` no larger than ``rnd.max_output_tokens``. The main process
only waits for the call to return: no timeout, signal or thread interruption is applied here.
"""
from __future__ import annotations

import json
import time

from . import backend as B
from .diagnose import prompt_view

PLAN_SYSTEM = ("You plan one round of continued training of an industrial model. Reply with ONLY one JSON object: "
               '{"hypothesis":str<=300 chars,"experiments":[{"tool":name,"params":{}}] (1-2 tools from "tools"; '
               'plain always runs as control),"expected":str<=120,"widen":bool,"new_tool":bool,"notes":[cited note ids]}. '
               "Match tools to the report flags; numbers are measurements.")
CHOOSE_SYSTEM = ("Pick the artifact to keep for this round from \"options\": every option passed the program's "
                 "decision table (rank 1 is the table's first choice); \"unavailable\" lists what is not selectable. "
                 "vs_parent: measured gain (+ = better); quote it verbatim, never compute numbers. "
                 'Reply with ONLY one JSON object: {"choice":name,"reason":one sentence <=200 chars,'
                 '"lesson":{"symptom":str,"action":str,"effect":str},"notes":[cited note ids]}.')
CONFIRM_SYSTEM = ("The training and validation data are unchanged since the last round. Reply with ONLY one JSON object: "
                  '{"choice":one of "options","reason":str<=120}.')


def dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def parse_reply(text: str):
    """The JSON object in a reply, tolerating fences and a closed think block; None when absent."""
    text = (text or "").strip()
    if text.startswith("<think>"):
        text = text.partition("</think>")[2].strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[4:] if text.lower().startswith("json") else text
    for part in (text, text[text.find("{"):text.rfind("}") + 1] if "{" in text else ""):
        try:
            value = json.loads(part)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def fit_messages(system: str, payload: dict, limit: int, shrink) -> list[dict]:
    """Messages within ``limit`` characters; ``shrink(payload)`` returns a smaller payload or None."""
    while True:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": dump(payload)}]
        if sum(len(m["content"]) for m in messages) <= limit:
            return messages
        smaller = shrink(payload)
        if smaller is None or smaller == payload:
            # Nothing left to trim (or a step that changed nothing): send the complete JSON (a cut payload
            # would not parse).
            return messages
        payload = smaller


current_step = None        # the step of the call in progress (ask), for a model function that logs it


def ask(model_fn, messages, *, max_tokens: int, max_output_tokens: int | None, step: str) -> dict:
    """One real model call. Returns {call_id, text, parsed, step, seconds, chars}.

    ``model_fn`` None makes no call (threshold choose_call false): the record has no call id, an empty text and an
    empty parsed reply, so the caller takes its rule default."""
    global current_step
    limit = max_tokens if not max_output_tokens else max(1, min(max_tokens, int(max_output_tokens)))
    if model_fn is None:
        return {"call_id": None, "text": "", "parsed": {}, "step": step, "seconds": 0.0,
                "chars": sum(len(m["content"]) for m in messages), "max_tokens": limit, "finish_reason": None,
                "skipped": True}
    started = time.perf_counter()
    current_step = step
    try:
        receipt = model_fn(messages, max_tokens=limit, temperature=0, enable_thinking=False)
    finally:
        current_step = None
    text = getattr(receipt, "text", "") or ""
    finish = None
    try:
        finish = receipt.response["choices"][0].get("finish_reason")
    except (AttributeError, KeyError, IndexError, TypeError):
        pass
    return {"call_id": getattr(receipt, "call_id", None), "text": text, "parsed": parse_reply(text), "step": step,
            "seconds": round(time.perf_counter() - started, 3), "chars": sum(len(m["content"]) for m in messages),
            "max_tokens": limit, "finish_reason": finish}


def salvage(text: str, key: str) -> str | None:
    """The string value of ``key`` from a reply whose JSON is incomplete (e.g. cut at max_tokens).

    ``choice`` must be a complete string; a free-text field (reason) may be cut and is marked with "...".
    """
    import re
    found = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)(")?' % re.escape(key), text or "")
    if not found:
        return None
    if found.group(2) is None:
        return None if key == "choice" else found.group(1).strip() + "..."
    return found.group(1)


# ---------------------------------------------------------------- planning

def default_experiment(report: dict, tools: dict) -> list[dict]:
    """Deterministic fallback: the first toolbox tool whose symptoms match a report flag."""
    for flag in report.get("flags", []):
        for name, tool in tools.items():
            if name != "plain" and flag in getattr(tool, "symptoms", []):
                return [{"tool": name, "params": {}}]
    for name in ("new_weight", "l2sp", "interpolate"):
        if name in tools:
            return [{"tool": name, "params": {}}]
    others = [n for n in tools if n != "plain"]
    return [{"tool": others[0], "params": {}}] if others else []


def _flag(reply: dict, key: str, problems: list[str]) -> bool:
    """A yes/no field of the plan: a JSON boolean as it is; the strings true/yes/1 and false/no/0/"" (any case);
    a missing field or null is no. Anything else is no, and noted (bool("false") would be yes)."""
    value = reply.get(key)
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes", "1"):
            return True
        if text in ("false", "no", "0", ""):
            return False
    problems.append(f"{key} is not a yes/no value")
    return False


def validate_plan(reply, tools: dict, notebook, max_experiments: int = 2) -> tuple[dict | None, list[str]]:
    """Checked plan or (None, problems). Unknown tools are dropped; parameters are clipped by the tools. Fields of
    the wrong type take their defaults (experiments: a list; hypothesis and expected: text; widen and new_tool:
    yes/no, ``_flag``) and are noted, so a reply with one bad field keeps its usable experiments."""
    problems = []
    if not isinstance(reply, dict):
        return None, ["reply is not a JSON object"]
    experiments = []
    listed = reply.get("experiments")
    if listed is not None and not isinstance(listed, list):
        problems.append("experiments is not a list")
        listed = []
    for item in listed or []:
        if not isinstance(item, dict) or not isinstance(item.get("tool"), str):
            problems.append("experiment without tool name")
            continue
        name = item["tool"].strip()
        if name == "plain":
            continue
        if name not in tools:
            problems.append(f"unknown tool {name}")
            continue
        params = item.get("params") if isinstance(item.get("params"), dict) else {}
        experiments.append({"tool": name, "params": params})
        if len(experiments) == max_experiments:
            break
    hypothesis = reply.get("hypothesis")
    if hypothesis is not None and not isinstance(hypothesis, str):
        problems.append("hypothesis is not text")
        hypothesis = None
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        problems.append("missing hypothesis")
    if not experiments:
        problems.append("no usable experiment")
    if problems and not experiments:
        return None, problems
    expected = reply.get("expected")
    if expected is not None and not isinstance(expected, str):
        problems.append("expected is not text")
        expected = None
    plan = {"hypothesis": (hypothesis or "").strip()[:600] or "Model gave no hypothesis.",
            "experiments": experiments, "expected": (expected or "")[:240],
            "widen": _flag(reply, "widen", problems), "new_tool": _flag(reply, "new_tool", problems),
            "notes": notebook.valid(reply.get("notes")) if notebook is not None else []}
    return plan, problems


def listed_tools(report: dict, tools: dict, generic: int = 3) -> list[str]:
    """Tools shown to the model: those whose symptoms match a report flag, then up to ``generic`` tools
    without symptoms (general purpose). ``plain`` always runs and is listed first."""
    flags = set(report.get("flags", []))
    names = [n for n in tools if n != "plain"]
    matched = [n for n in names if flags & set(getattr(tools[n], "symptoms", []) or [])]
    general = [n for n in names if not getattr(tools[n], "symptoms", None)][:generic]
    listed = (["plain"] if "plain" in tools else []) + matched + [n for n in general if n not in matched]
    return listed if len(listed) > 1 else listed + [n for n in names if n not in listed][:generic]


def _plan_payload(report, notebook, tools, round_index, describe_fn, tool_chars, note_count=None):
    names = listed_tools(report, tools)
    text = describe_fn([tools[n] for n in names], max_chars=tool_chars) if describe_fn else ",".join(names)
    flags = report.get("flags", [])
    notes = notebook.render(600, flags=flags, tools=names) if notebook is not None else []
    if note_count is not None:
        notes = notes[:note_count]
    return {"step": "plan", "round": round_index, "report": prompt_view(report), "notes": notes, "tools": text}


def plan_experiments(model_fn, report: dict, notebook, tools: dict, *, round_index: int = 0,
                     max_output_tokens: int | None = None, thresholds=None, calls: list | None = None) -> dict:
    """Ask the model for the round's experiments; a malformed reply yields the default experiment.

    Returns the checked plan plus {"source": "model"|"default", "call": call record}.
    """
    th = thresholds or B.thresholds()
    try:
        describe_fn = B.tools().describe
    except Exception:  # the toolbox may be a test fake without describe
        describe_fn = None
    limit = int(th["prompt_chars"])
    budget = {"tool_chars": max(300, limit - 1000)}

    def shrink(payload):
        # Trim order: recent rounds, tool detail, then the least relevant notes (kept longest: they
        # carry the evidence chain of earlier decisions).
        if payload["report"].get("recent"):
            return dict(payload, report={k: v for k, v in payload["report"].items() if k != "recent"})
        while budget["tool_chars"] > 250:
            # Lower the tool budget until the tool text really gets shorter (two budgets can give the same text).
            budget["tool_chars"] -= 100
            text = _plan_payload(report, None, tools, round_index, describe_fn, budget["tool_chars"])["tools"]
            if text != payload["tools"]:
                return dict(payload, tools=text)
        if payload["notes"]:
            return dict(payload, notes=payload["notes"][:-1])
        return None

    payload = _plan_payload(report, notebook, tools, round_index, describe_fn, budget["tool_chars"])
    messages = fit_messages(PLAN_SYSTEM, payload, limit, shrink)
    call = ask(model_fn, messages, max_tokens=int(th["plan_tokens"]), max_output_tokens=max_output_tokens, step="plan")
    if calls is not None:
        calls.append(call)
    plan, problems = validate_plan(call["parsed"], tools, notebook, int(th["max_experiments"]))
    if plan is None:
        plan = {"hypothesis": "Default experiment for the report flags " + ",".join(report.get("flags", [])) +
                              " because the model reply was not a usable plan.",
                "experiments": default_experiment(report, tools), "expected": "", "widen": False,
                "new_tool": False, "notes": []}
        plan["source"] = "default"
    else:
        plan["source"] = "model"
    plan["problems"] = problems
    plan["call"] = {k: call[k] for k in ("call_id", "seconds", "chars", "max_tokens")}
    plan["raw"] = " ".join(call["text"].split())[:300]
    return plan


# ---------------------------------------------------------------- choice and confirmation

def choose_messages(options: list[dict], decision: dict, notebook, limit: int) -> list[dict]:
    """Choice prompt: the selectable options with new/old/all primary metric and table rank; blocked and gated
    candidates (and the parent, when candidates are eligible) only as one line marked not selectable."""
    listed = {o["name"] for o in options}
    others = [n for n in list(decision.get("blocked", {})) + list(decision.get("gated", {})) if n not in listed]
    if "parent" not in listed:
        others = ["parent"] + others
    payload = {"step": "choose", "tier": decision.get("tier"), "evidence": decision.get("evidence"),
               "metric": decision.get("metric"), "options": options, "ranked": decision.get("eligible", []),
               "unavailable": ("not selectable (blocked, gated or kept as reference): " + ", ".join(others))[:300]
               if others else "",
               "notes": notebook.render(400, flags=decision.get("flags", ()),
                                        tools=[o.get("tool") or "" for o in options]) if notebook is not None else []}

    def shrink(p):
        if p["notes"]:
            return dict(p, notes=p["notes"][:-1])
        if len(p["unavailable"]) > 83:
            # Cut once: the cut text is 83 characters, so this branch never fires again on its own output.
            return dict(p, unavailable=p["unavailable"][:80] + "...")
        if len(p["options"]) > 2:
            return dict(p, options=p["options"][:-1])
        return None
    return fit_messages(CHOOSE_SYSTEM, payload, limit, shrink)


def confirm_messages(summary: dict, options: list[str], limit: int) -> list[dict]:
    payload = {"step": "confirm", "options": options, **summary}
    return fit_messages(CONFIRM_SYSTEM, payload, limit, lambda p: None)


# ---------------------------------------------------------------- new tool code

CODE_SYSTEM = ("Write ONE new training tool in Python for the case the report describes; existing tools improved too "
               "little. Output exactly two comment lines and then ONE ```python code block, nothing else: "
               "line 1 '# name: <snake_case>', line 2 '# hypothesis: <one sentence>', then ```python, the code, ```. "
               "The code defines def train_tool(parent, train, api) and returns api.train(...). Keep it short: at most "
               "25 lines, no comments, so the whole reply fits the output limit. train.y holds class indices "
               "(classification) or targets; never use label strings. Allowed imports: math, numpy, torch, rsi.core, "
               "rsi.core.types, rsi.core.weights. No files, os, sys, network, eval/exec, getattr or dunder attributes. "
               "Use only the train rows given; start from parent.")


def code_api(disabled=()) -> str:
    """The api text of the code and repair prompts, with the accepted formats of the plan fields. Structure options
    of tools in thresholds disabled_tools are left out (widen; branch and api.BranchSpec; derived for derived_branch;
    regime_columns for regime_branch); the tool's child process rejects them too (newtool.plan_problem)."""
    off = {str(n) for n in disabled or ()}
    spec = ""
    if "branch" not in off:
        spec = ("api.BranchSpec(hidden=8, weight_decay=1e-3, novelty_gate=False" +
                (", derived=[]" if "derived_branch" not in off else "") +
                (", regime_columns=None" if "regime_branch" not in off else "") + "). ")
    return ("api.train(parent, train, plan) continues training from parent and returns Trained. "
            "api.TrainPlan(tool, params, epochs=5, learning_rate=None, sample_weight=None or array len(train.y) >=0, "
            "class_weight=None or array len(parent.meta['classes']) >=0, l2sp=0.0, "
            "freeze=() of 'w1','b1','w2','b2','branch','calib', " +
            ("widen=0, " if "widen" not in off else "") + ("branch=None, " if "branch" not in off else "") +
            "calibration=None, loss (see 'losses'), early_stop=None or {'source':'holdout','fraction':0.2,"
            "'patience':2}, post=[] or a list of {'op':'interpolate','alphas':[0.5,1.0],'select':'holdout'} "
            "(alphas in (0,1]; select holdout|validation; optional fraction, metric) or "
            "{'op':'solve_output','ridge':1e-3}, members=1). " + spec +
            "train.x (n,d) raw features, train.y, train.new (bool, this stage), train.group (arrival stage). "
            "api.np is numpy.")


CODE_API = code_api()  # nothing disabled
LOSSES = {"classification": "loss kinds for this task: {'kind':'default'} or {'kind':'focal','gamma':2.0} "
                              "(gamma 0-5); train.y holds class indices 0..k-1",
          "regression": "loss kinds for this task: {'kind':'default'} or {'kind':'asymmetric','over':1.3,'under':1.0} "
                        "(positive weights for over- and under-estimation); train.y holds targets"}
CODE_EXAMPLE = ("def train_tool(parent, train, api):\n"
                "    w = api.np.where(train.new, 4.0, 1.0)\n"
                "    plan = api.TrainPlan(tool='example', params={}, epochs=4, sample_weight=w, l2sp=1e-3)\n"
                "    return api.train(parent, train, plan)")


def code_messages(report: dict, tried: list[str], limit: int, disabled=()) -> list[dict]:
    payload = {"step": "code", "report": prompt_view(report), "tried": tried[-6:], "api": code_api(disabled),
               "losses": LOSSES.get(report.get("task"), LOSSES["regression"]), "example": CODE_EXAMPLE}

    def shrink(p):
        if p["report"].get("recent"):
            return dict(p, report={k: v for k, v in p["report"].items() if k != "recent"})
        if p["tried"]:
            return dict(p, tried=p["tried"][1:])  # the oldest attempt goes first; the newest stay in view
        return None
    return fit_messages(CODE_SYSTEM, payload, limit, shrink)


def parse_code(text: str) -> dict:
    """{name, hypothesis, code, problems} from a code reply."""
    import re
    text = text or ""
    if text.lstrip().startswith("<think>"):
        text = text.partition("</think>")[2]
    name = re.search(r"#\s*name:\s*([A-Za-z_][A-Za-z0-9_]{0,40})", text)
    hypothesis = re.search(r"#\s*hypothesis:\s*(.+)", text)
    problems = []
    # The first fenced block (```python, ```py or bare ```); an unclosed fence (reply cut at max_tokens)
    # yields everything after it. Without any fence the whole reply is the code.
    opening = re.search(r"```[ \t]*(?:python|py)?[ \t]*\r?\n", text)
    if opening:
        rest = text[opening.end():]
        closing = rest.find("```")
        if closing < 0:
            problems.append("code block not closed (reply probably cut at max_tokens)")
            code = rest
        else:
            code = rest[:closing]
    else:
        code = text
    if "def train_tool" not in code:
        problems.append("reply has no train_tool function")
        if not opening:
            code = ""
    return {"name": (name.group(1).lower() if name else "new_tool"),
            "hypothesis": (hypothesis.group(1).strip()[:300] if hypothesis else "Model gave no hypothesis."),
            "code": code.strip() + "\n" if code.strip() else "", "problems": problems}


def write_tool(model_fn, report: dict, *, tried: list[str], max_output_tokens=None, thresholds=None,
               calls: list | None = None) -> dict:
    """Third call of a round: ask the model for a new tool's code (thinking off, temperature 0)."""
    th = thresholds or B.thresholds()
    messages = code_messages(report, tried, int(th.get("code_prompt_chars", 2600)), th.get("disabled_tools") or ())
    call = ask(model_fn, messages, max_tokens=int(th["code_tokens"]), max_output_tokens=max_output_tokens, step="code")
    if calls is not None:
        calls.append(call)
    out = parse_code(call["text"])
    out["call"] = {k: call[k] for k in ("call_id", "seconds", "chars", "max_tokens", "finish_reason")}
    if call.get("finish_reason") == "length":
        out["problems"].append(f"reply stopped at the {call['max_tokens']}-token limit")
    return out


REPAIR_SYSTEM = ("The training tool below failed. Fix it and reply in the same format: exactly two comment lines "
                 "('# name: <snake_case>', '# hypothesis: <one sentence>') and then ONE ```python code block, nothing "
                 "else. Keep it at most 25 lines, no comments. Same rules as before: def train_tool(parent, train, api) "
                 "returning api.train(...); only the listed imports and loss kinds; only the train rows.")


def repair_messages(report: dict, code: str, error: str, limit: int, disabled=()) -> list[dict]:
    payload = {"step": "repair", "error": error[:400], "code": code[:2500], "api": code_api(disabled),
               "losses": LOSSES.get(report.get("task"), LOSSES["regression"])}

    def shrink(p):
        if len(p["code"]) > 1500:
            return dict(p, code=p["code"][:1500])
        return None
    return fit_messages(REPAIR_SYSTEM, payload, limit, shrink)


def repair_tool(model_fn, report: dict, code: str, error: str, *, max_output_tokens=None, thresholds=None,
                calls: list | None = None) -> dict:
    """One repair call for a tool that failed its static check or isolated run."""
    th = thresholds or B.thresholds()
    messages = repair_messages(report, code, error, int(th.get("code_prompt_chars", 2600)) + 1500,
                               th.get("disabled_tools") or ())
    call = ask(model_fn, messages, max_tokens=int(th["code_tokens"]), max_output_tokens=max_output_tokens, step="repair")
    if calls is not None:
        calls.append(call)
    out = parse_code(call["text"])
    out["call"] = {k: call[k] for k in ("call_id", "seconds", "chars", "max_tokens", "finish_reason")}
    if call.get("finish_reason") == "length":
        out["problems"].append(f"reply stopped at the {call['max_tokens']}-token limit")
    return out


# ---------------------------------------------------------------- mock model

class MockReceipt:
    def __init__(self, call_id, text):
        self.call_id = call_id
        self.response = {"id": call_id, "choices": [{"message": {"role": "assistant", "content": text}}]}
        self.text = text


def mock_reply(messages, options=None, *, plan_tool: str | None = None, choose: str | None = None,
               retrain_rounds=(), code: str | None = None, repair_code: str | None = None) -> str:
    """Rule-based stand-in for the driver model (tests and local drills).

    plan: the first listed tool (or ``plan_tool``); choose: the top ranked option (or ``choose``);
    confirm: the first option. Reads only the last user message, as the real model would.
    """
    try:
        payload = json.loads(messages[-1]["content"])
    except (ValueError, KeyError, IndexError, TypeError):
        return "{}"
    step = payload.get("step")
    if step == "plan":
        text = payload.get("tools", "")
        listed = [line.split(":", 1)[0].strip() for line in text.splitlines() if ":" in line]
        listed = [n for n in listed if n != "plain"] or [""]
        first = plan_tool or listed[0]
        notes = [line.split()[0] for line in payload.get("notes", [])[:1]]
        return dump({"hypothesis": f"Flags {payload['report'].get('flags')} suggest {first}.",
                     "experiments": [{"tool": first, "params": {}}], "expected": "lower error on new rows",
                     "widen": False, "new_tool": False, "notes": notes})
    if step == "choose":
        names = [o["name"] for o in payload.get("options", [])]
        pick = choose or (payload.get("ranked") or names or ["parent"])[0]
        return dump({"choice": pick, "reason": f"{pick} ranks first under the program rules.",
                     "lesson": {"symptom": f"{payload.get('tier')} drift, {payload.get('evidence')} evidence",
                                "action": pick, "effect": "see measured gain"},
                     "notes": [line.split()[0] for line in payload.get("notes", [])[:1]]})
    if step == "code":
        body = code if code is not None else CODE_EXAMPLE.replace("'example'", "'mock_tool'")
        return "# name: mock_tool\n# hypothesis: weight new rows more.\n```python\n" + body + "\n```"
    if step == "repair":
        body = repair_code if repair_code is not None else CODE_EXAMPLE.replace("'example'", "'mock_tool'")
        return "# name: mock_tool\n# hypothesis: repaired.\n```python\n" + body + "\n```"
    if step == "confirm":
        opts = payload.get("options") or ["parent"]
        if payload.get("round") in retrain_rounds and "retrain" in opts:
            return dump({"choice": "retrain", "reason": "Last round still improved; train once more."})
        return dump({"choice": opts[0], "reason": "Data unchanged; keep the parent."})
    return "{}"


class MockModel:
    """Callable like ``rnd.model``; ``replies`` (list of str) are returned in order before the rule-based reply."""

    def __init__(self, replies=None, **rules):
        self.replies = list(replies or [])
        self.rules = rules
        self.requests = []
        self.call_ids = []

    def __call__(self, messages, **options):
        self.requests.append({"messages": messages, "options": options})
        text = self.replies.pop(0) if self.replies else mock_reply(messages, options, **self.rules)
        call_id = f"mock-call-{len(self.requests)}"
        self.call_ids.append(call_id)
        return MockReceipt(call_id, text)


def host_model(**rules):
    """Model function for the SDK host stand-in: (bound_messages, options) -> response with request_id."""
    counter = {"n": 0}

    def model(messages, options):
        counter["n"] += 1
        text = mock_reply(messages, options, **rules)
        call_id = f"host-call-{counter['n']}"
        return {"request_id": call_id, "id": call_id, "choices": [{"message": {"role": "assistant", "content": text}}]}
    return model


def sim_model(**rules):
    """Model function for the local simulator: (messages, options) -> chat completion response."""
    def model(messages, options):
        text = mock_reply(messages, options, **rules)
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
    return model


# ---------------------------------------------------------------- adapters

class ResponseReceipt:
    """Receipt built from an OpenAI-style response (same fields the SDK's ModelReceipt exposes)."""

    def __init__(self, call_id, response):
        self.call_id, self.response = call_id, response if isinstance(response, dict) else {}

    @property
    def text(self) -> str:
        try:
            content = self.response["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            return ""
        if isinstance(content, list):  # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content if isinstance(content, str) else ""

    @property
    def finish_reason(self):
        try:
            return self.response["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            return None


def as_model_fn(llm, prefix: str = "live"):
    """Wrap a host-side model ``(messages, options) -> response`` (e.g. LiveLLM of scripts/rsi_llm_live.py,
    or the simulator's MockLLM) into the ``rnd.model(messages, **options)`` call shape.

    The wrapper adds nothing of its own: no timeout, retry or interruption; it returns once ``llm`` returns.
    """
    counter = {"n": 0}

    def model_fn(messages, **options):
        counter["n"] += 1
        response = llm(messages, dict(options))
        call_id = (response.get("id") if isinstance(response, dict) else None) or f"{prefix}-call-{counter['n']}"
        return ResponseReceipt(str(call_id), response)
    return model_fn
