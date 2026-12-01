"""Library of model-written tools (spec 5.5), kept in /state across rounds.

Every attempt (code, hypothesis, check results) is recorded. A tool joins the library only after it
won under the decision table and was launched; later rounds offer it to the model as a named tool
``lib_<name>`` and run it isolated again. At most ``max_new_tools`` attempts per run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import backend as B

FOLDER = "rsi"
FILE = "toolbook.json"
PREFIX = "lib_"


def code_digest(code: str) -> str:
    return "sha256:" + hashlib.sha256(code.encode("utf-8")).hexdigest()


class LibraryTool:
    """A library tool as the planner sees it (name, summary, params, symptoms, risks)."""

    def __init__(self, name: str, item: dict):
        self.name = PREFIX + name
        self.summary = ("model-written: " + item.get("hypothesis", ""))[:200]
        self.params: dict = {}
        self.symptoms = list(item.get("flags", []))
        self.risks = "generated code; runs isolated with time and memory limits"
        self.code = item["code"]

    def plans(self, ctx, **params):
        return []  # run through the isolated runner, never in process


class ToolBook:
    def __init__(self):
        self.attempts: list[dict] = []
        self.tools: dict[str, dict] = {}

    @classmethod
    def load(cls, state_dir) -> "ToolBook":
        book = cls()
        if state_dir:
            try:
                data = json.loads((Path(state_dir) / FOLDER / FILE).read_text(encoding="utf-8"))
                book.attempts, book.tools = list(data.get("attempts", [])), dict(data.get("tools", {}))
            except (OSError, ValueError):
                pass
        return book

    def save(self, state_dir) -> None:
        folder = Path(state_dir) / FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        (folder / FILE).write_text(json.dumps({"version": 1, "attempts": self.attempts[-12:], "tools": self.tools},
                                              ensure_ascii=False, sort_keys=True), encoding="utf-8")

    def can_write(self, limit: int) -> bool:
        return len(self.attempts) < int(limit)

    def unique_name(self, name: str) -> str:
        taken = set(self.tools) | {a["name"] for a in self.attempts}
        base, n = name, 2
        while name in taken:
            name, n = f"{base}_{n}", n + 1
        return name

    def record(self, attempt: dict) -> None:
        self.attempts.append(attempt)

    def adopt(self, name: str, code: str, hypothesis: str, flags, round_index: int, gain: float) -> None:
        self.tools[name] = {"code": code, "code_sha256": code_digest(code), "hypothesis": hypothesis,
                            "flags": sorted(set(flags)), "round": round_index, "wins": 1, "gain": round(gain, 4)}

    def win(self, name: str) -> None:
        if name in self.tools:
            self.tools[name]["wins"] = int(self.tools[name].get("wins", 0)) + 1

    def as_tools(self) -> dict:
        return {PREFIX + name: LibraryTool(name, item) for name, item in self.tools.items()}


def _refresh_heads(state, plan, parent, train, val, task, th, history: list, entry: dict):
    """Threshold refresh_heads for a model-written tool: the child cannot run post operations, so the view heads
    refit that ``rsi.strategy.race.refresh_plan`` appends to every other candidate runs here, in process, on the
    child's state (all training rows, no row weights: the child trains on every row). Off, or when a condition of
    refresh_plan fails, the state comes back unchanged; entry flag ``heads_refresh`` as in the race."""
    from rsi.core import postops
    from .race import refresh_plan
    refreshed = refresh_plan(plan, parent, task, th or {})
    if refreshed is plan:
        return state
    for op in refreshed.post[len(plan.post or []):]:
        state, record = postops.run(state, train, None, val, op, {"parent": parent, "train": train})
        history.append(record)
    entry["heads_refresh"] = True
    return state


def isolated_entry(name: str, code: str, source: str, parent, parent_dir, train, val, task, work, th) -> dict:
    """Run a model-written tool in its isolated child and turn the result into a race entry."""
    from rsi.core.types import TrainPlan, Trained
    from .newtool import ToolLimits, run_tool
    from .race import measure
    limits = ToolLimits(max_chars=int(th["new_tool_max_chars"]), timeout_s=float(th["new_tool_timeout_s"]),
                        memory_mb=int(th["new_tool_memory_mb"]))
    outcome = run_tool(code, name, Path(parent_dir), train, Path(work), limits, disabled=th.get("disabled_tools") or ())
    label = ("new_" if source == "new" else PREFIX) + name
    entry = {"name": label, "kind": "train", "tool": label, "source": source,
             "params": {"code_sha256": code_digest(code), "source": source}, "ok": outcome.ok, "qualified": False,
             "checks": list(outcome.problems), "seconds": round(outcome.seconds, 3),
             "error_text": None if outcome.ok else f"{outcome.stage}: {'; '.join(outcome.problems)}"[:300],
             "isolation": outcome.to_dict() | {"stderr": outcome.stderr[-300:]},
             # The child trains on every training row, so no holdout rows stay unseen: no holdout term. Under a
             # blended ranking the decision table orders such an entry after those with one (and after plain).
             "holdout_note": "isolated run trained on all rows: no holdout term"}
    if not outcome.ok:
        return entry
    state = B.core().load_model(Path(outcome.out_dir))
    plan = TrainPlan(tool=label, params=dict(entry["params"]), epochs=int(state.meta.get("epochs", 0) - parent.meta.get("epochs", 0)) or 1)
    entry["plan"] = plan
    history = []
    state = _refresh_heads(state, plan, parent, train, val, task, th, history, entry)
    entry["trained"] = Trained(state=state, history=history, seconds=outcome.seconds,
                               steps_added=int(state.meta["steps"]) - int(parent.meta["steps"]))
    entry.update(measure(state, val, task))
    from .race import output_checks
    bad = output_checks(entry)
    entry["checks"].extend(bad)
    entry["qualified"] = B.finite(entry["loss"].get("all")) and not bad
    if not B.finite(entry["loss"].get("all")):
        entry["checks"].append("non-finite validation metric")
    return entry
