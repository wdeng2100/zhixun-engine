"""Contest submission module: ``train(rnd)`` runs one round of the four-step loop, ``predict`` serves rows.

Run through the SDK entry (``python3 /app/harness.py describe|train|predict``) with
``CONTEST_SUBMISSION=rsi.harness.submission``.

Round outline (spec section 2): check-up -> model plans experiments -> race against plain from the
same parent -> decision table -> platform measurement -> model chooses within the eligible set.
Rounds whose data are unchanged do a brief confirmation (one real call). The main process only waits
for SDK calls to return; it never adds timeouts, signals or thread interruption around them.

Ablation and rsi-4 switches (thresholds; every default reproduces the behaviour without the key):
``notebook`` false hides notebook entries, cautions and history-derived fields (recent rounds, retry list,
earlier attempts) from every prompt while still recording them; ``disabled_tools`` removes tools from the
model's menu, the default fallback and the rule candidates (plain always runs as the control);
``strategy_layer`` false races only plain and the rule-added new-focus candidates (the plan call and the final
choice still go to the model; no model-written tool is requested); ``own_adam_steps`` applies to every raced
plan; ``interpolate_select`` is the default of the interpolate tool's ``select`` parameter.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

TASKS = ("classification", "regression")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
LOG_FILE = "log.json"
TEXT_LIMIT = 4000
CONFIG_LIMIT = 65536


def log(message: str) -> None:
    print(f"[rsi] {message}", file=sys.stderr, flush=True)


def prior_note(prior: dict | None, limit: int = 600) -> str:
    """Compact class-mask summary of a view_heads record (prior_classes "vanished"; '' otherwise): the masked
    classes, then per class "name latest/k/e ratio branch" (rows in the latest stage; the window's rows of the
    class and its expected rows; k/e to two significant digits; released / masked / kept / present), masked
    classes first and then by ratio over tau. Over ``limit`` only the masked classes and the two nearest to the
    threshold stay."""
    if not prior or prior.get("mode") != "vanished":
        return ""
    tau = float(prior.get("tau") or 0.05)
    branch = {"released": "released", "vanished": "masked", "kept": "kept", "present": "present"}
    items = sorted((prior.get("classes") or {}).items(),
                   key=lambda kv: (kv[1].get("factor", 1.0) >= 1.0,
                                   float("inf") if kv[1].get("ratio") is None else kv[1]["ratio"] / tau, kv[0]))
    masked = [name for name, v in items if v.get("factor", 1.0) < 1.0]

    def part(name, v):
        ratio = "-" if v.get("ratio") is None else f"{v['ratio']:.2g}"
        return f"{name} {v.get('latest', '-')}/{v.get('k')}/{v.get('e', 0):.3g} {ratio} {branch.get(v.get('state'), v.get('state'))}"

    head = f" Prior(tau {tau:g}, expect {prior.get('expect')}): masked {masked or '-'}; "
    text = head + "; ".join(part(n, v) for n, v in items) + "."
    if len(text) > limit:
        keep = [(n, v) for n, v in items if n in masked] + [(n, v) for n, v in items if n not in masked][:2]
        text = head + "; ".join(part(n, v) for n, v in keep) + "."
    return text[:limit]


def heads_note(trained) -> str:
    """What the view heads of a trained candidate were chosen on, for the round's change summary ('' without them).
    A class-mask summary (``prior_note``) comes first and the heads' record fills the rest of the 1600 characters."""
    record = next((h for h in reversed(getattr(trained, "history", None) or [])
                   if isinstance(h, dict) and h.get("post") == "view_heads"), None)
    if not record:
        return ""
    names = ("applied", "selected_by", "pair", "pair_views", "pair_shrink", "share", "full_view", "shrink", "c_full",
             "scores", "switch", "families", "old_rows", "validation_alone", "stress", "why")
    prior = prior_note(record.get("prior"))
    return prior + " Heads: " + json.dumps({k: record[k] for k in names if k in record}, sort_keys=True,
                                           separators=(",", ":"))[:1600 - len(prior)] + "."


def clip_bytes(text: str, limit: int = TEXT_LIMIT) -> str:
    """Non-empty text of at most ``limit`` UTF-8 bytes."""
    text = " ".join(str(text or "").split()) or "(none)"
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    return raw[:limit - 3].decode("utf-8", errors="ignore") + "..."


def number(value) -> str:
    """A metric value for prompts and records: three decimals, three significant digits below 0.1."""
    value = float(value)
    return f"{value:.3f}" if value == 0 or abs(value) >= 0.1 else f"{value:.3g}"


def clean(value):
    """JSON-safe copy: numpy scalars to Python, arrays and objects dropped or summarized."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items() if not isinstance(v, np.ndarray) and not hasattr(v, "trunk")}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return round(v, 6) if np.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)[:200]


def fit_config(config: dict, limit: int = CONFIG_LIMIT) -> dict:
    """Configuration within the SDK byte limit; detail sections are dropped first."""
    config = clean(config)
    for key in ("results", "report", "decision", "calls", "plan", None):
        size = len(json.dumps(config, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
        if size <= limit:
            return config
        if key is None:
            return {k: config[k] for k in ("rsi", "round", "selected") if k in config}
        config.pop(key, None)
    return config


def workspace(rnd) -> Path:
    root = Path(os.environ.get("RSI_WORKSPACE") or os.environ.get("CONTEST_WORK") or "/workspace")
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"round-{rnd.round_index}-", dir=root))


# ---------------------------------------------------------------- state

def read_log(state_dir) -> list[dict]:
    if not state_dir:
        return []
    try:
        data = json.loads((Path(state_dir) / "rsi" / LOG_FILE).read_text(encoding="utf-8"))
        return list(data.get("rounds", []))
    except (OSError, ValueError):
        return []


def save_state(rnd, work: Path, arrivals_info, notebook, rounds: list[dict], toolbook=None) -> str:
    """Copy /state, write the fingerprint record, notebook, tool library and round log, upload."""
    from rsi.strategy.arrivals import write_arrivals
    folder = rnd.state_workspace(work / "state")
    write_arrivals(arrivals_info, folder)
    notebook.save(folder)
    if toolbook is not None:
        toolbook.save(folder)
    (folder / "rsi").mkdir(parents=True, exist_ok=True)
    (folder / "rsi" / LOG_FILE).write_text(json.dumps({"version": 1, "rounds": clean(rounds[-30:])},
                                                      ensure_ascii=False), encoding="utf-8")
    return rnd.save_state(folder)


# ---------------------------------------------------------------- parent

def fetch_parent(rnd, work: Path) -> Path:
    """Copy every declared parent checkpoint file (main and extension) after the SDK digest check."""
    target = work / "parent"
    for relative in rnd.parent.descriptor["checkpoint_paths"]:
        source = rnd.parent.path(relative)
        destination = target.joinpath(*relative.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return target


MAIN_FILE = "checkpoint.npz"
RECORD_FILES = ("training.json", "history.jsonl")


def declared_files(out: Path, exported) -> list[str]:
    """Every file of the candidate directory, main checkpoint first (CONTEST_ARTIFACT_PATH points at it):
    checkpoint.npz, extension.npz (if any), training.json, history.jsonl, then anything else."""
    present = sorted(p.relative_to(out).as_posix() for p in Path(out).rglob("*") if p.is_file())
    order = [MAIN_FILE] + [n for n in exported if n != MAIN_FILE] + list(RECORD_FILES)
    ordered = [n for n in dict.fromkeys(order) if n in present]
    if not ordered or ordered[0] != MAIN_FILE:
        raise ValueError("candidate directory lacks checkpoint.npz")
    return ordered + [n for n in present if n not in ordered]


def restore(rnd, artifact_id: str, work: Path) -> Path:
    return rnd.restore_artifact(artifact_id, str(work / "history" / artifact_id.replace("/", "_")))


# ---------------------------------------------------------------- round

class RoundRun:
    def __init__(self, rnd):
        from rsi.strategy import backend as B
        self.rnd, self.B = rnd, B
        self.th = B.thresholds()
        self.t0 = time.perf_counter()
        self.calls: list[dict] = []
        self.history_ids: list[str] = []
        self.anomalies: list[str] = []
        self.timing: dict = {}
        self.focus = []  # rule-added new-focus (label, plan) pairs of this round (threshold new_focus)
        self.new_tool_skipped = None  # why a triggered new tool was not written (threshold new_tool_unrankable_skip)
        self.time_skips = []          # optional steps left out for lack of round time (time_allows)
        self.sleep = time.sleep       # waits between model-call retries (tests replace it)

    @property
    def notebook_on(self) -> bool:
        """Threshold notebook (default true): prompts show notebook entries, cautions and history fields."""
        return bool(self.th.get("notebook", True))

    @property
    def strategy_on(self) -> bool:
        """Threshold strategy_layer (default true): the model's tool choices are trained."""
        return bool(self.th.get("strategy_layer", True))

    def prompt_notebook(self):
        """The notebook as the prompts see it: None when threshold notebook is false (entries are still kept)."""
        return self.notebook if self.notebook_on else None

    def prompt_report(self, report: dict) -> dict:
        """The check-up report for a prompt: without the history-derived fields when threshold notebook is false."""
        if self.notebook_on:
            return report
        return {k: v for k, v in report.items() if k not in ("recent", "retry")}

    def round_tools(self) -> tuple[dict, dict]:
        """Toolbox plus library tools for this round, after disabled_tools and interpolate_select; with a note."""
        tools = {**self.B.tools().registry(), **self.toolbook.as_tools()}
        disabled = [str(n) for n in (self.th.get("disabled_tools") or [])]
        # Tools marked optional are offered only when threshold extra_tools lists them.
        extra = {str(n) for n in (self.th.get("extra_tools") or [])}
        optional_off = [n for n, t in tools.items() if getattr(t, "optional", False) and n not in extra]
        for name in optional_off:
            tools.pop(name)
        removed = [n for n in disabled if n in tools and n != "plain"]
        for name in removed:
            tools.pop(name)
        note = {"status": "switches", "own_adam_steps": bool(self.th.get("own_adam_steps", False)),
                "interpolate_select": self.th.get("interpolate_select", "validation"),
                "regime_rule": self.th.get("regime_rule", "legacy"), "notebook": self.notebook_on,
                "strategy_layer": self.strategy_on, "disabled_tools": removed,
                "max_new_tools": self.th.get("max_new_tools"), "new_focus": bool(self.th.get("new_focus", False))}
        if extra:
            note["extra_tools"] = sorted(n for n in extra if n in tools)
        if "plain" in disabled:
            note["plain_kept"] = "plain is the control and always runs"
        select = self.th.get("interpolate_select", "validation")
        tool = tools.get("interpolate")
        if select != "validation" and tool is not None:
            spec = tool.params.get("select")
            if spec is not None and select in spec["range"]:
                tool.params = dict(tool.params)  # the instance's own copy; the class spec stays unchanged
                tool.params["select"] = dict(spec, default=select)
            else:
                note["interpolate_select_ignored"] = f"{select!r} is not a select value of the interpolate tool"
        return tools, note

    # .............................................................. host calls
    def trace(self, what: str, phase: str, **meta) -> None:
        """One stderr progress line per host request, before and after (meta data only: step, seconds, ids), so a
        container ended from outside still leaves where the round was."""
        extra = "".join(f" {k}={v}" for k, v in meta.items() if v is not None)
        log(f"r{getattr(self.rnd, 'round_index', '?')} {what} {phase} t={self.elapsed():.1f}{extra}")

    RETRY_WAITS = (5.0, 15.0)

    def model_call(self, messages, **options):
        """rnd.model with progress lines. A MODEL_RECEIPT_INVALID while the session is healthy (the host answered,
        but the receipt lacks its call id or response; the SDK has cleared _outcome_unknown) is the only error after
        which the same request is sent again: at most twice, after 5 s and 15 s, when the round has that time left.
        Every attempt is noted (anomalies, stderr); any other error, and a lost host, are raised as they are."""
        from rsi.strategy import llm
        step = llm.current_step
        attempt = 0
        while True:
            started = time.perf_counter()
            self.trace("model_request", "sent", step=step, attempt=attempt + 1 if attempt else None)
            try:
                receipt = self.rnd.model(messages, **options)
            except Exception as exc:
                code = getattr(exc, "code", "")
                self.trace("model_request", "failed", step=step, seconds=f"{time.perf_counter() - started:.1f}",
                           code=code or type(exc).__name__)
                waits = self.RETRY_WAITS
                if code != "MODEL_RECEIPT_INVALID" or host_lost(self.rnd, exc) or attempt >= len(waits):
                    raise
                wait = waits[attempt]
                if self.time_left() < wait:
                    self.anomalies.append(f"model call {step}: {code}; no retry, {self.time_left():.0f} s left")
                    raise
                attempt += 1
                self.anomalies.append(f"model call {step}: {code}; retry {attempt} of {len(waits)} after {wait:.0f} s")
                self.sleep(wait)
                continue
            self.trace("model_request", "returned", step=step, seconds=f"{time.perf_counter() - started:.1f}",
                       call=getattr(receipt, "call_id", None))
            return receipt

    def host(self, what: str, fn, *args, meta: dict | None = None, **kwargs):
        """One host request (history, submit_candidate, restore_artifact, save_state, finish) between progress lines."""
        started = time.perf_counter()
        self.trace(what, "sent", **(meta or {}))
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:
            self.trace(what, "failed", seconds=f"{time.perf_counter() - started:.1f}",
                       code=getattr(exc, "code", "") or type(exc).__name__, **(meta or {}))
            raise
        self.trace(what, "returned", seconds=f"{time.perf_counter() - started:.1f}", **(meta or {}))
        return out

    def tick(self, name: str) -> None:
        self.timing[name] = round(time.perf_counter() - self.t0, 3)

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def round_budget(self) -> float:
        """Seconds this round may use from its start: threshold round_budget_s, and with a positive host limit
        (rnd.wall_seconds, the SDK's start frame) at most that limit minus reserve_s; the same absolute deadline
        (t0 + budget) governs every later step."""
        budget = float(self.th["round_budget_s"])
        wall = getattr(self.rnd, "wall_seconds", None)
        if isinstance(wall, (int, float)) and not isinstance(wall, bool) and wall > 0:
            budget = min(budget, float(wall) - float(self.th["reserve_s"]))
        return budget

    def time_left(self) -> float:
        """Seconds left before the round's deadline, after the reserve kept for submitting and finishing."""
        return self.round_budget() - self.elapsed() - float(self.th["reserve_s"])

    def time_allows(self, step: str) -> bool:
        """Optional steps (new tool, isolated run, repair call) start only with at least their limit
        (new_tool_timeout_s) left; a skip is recorded (``time_skips``)."""
        limit = float(self.th["new_tool_timeout_s"])
        left = self.time_left()
        if left >= limit:
            return True
        self.time_skips.append({"step": step, "seconds_left": round(left, 1), "needed": limit})
        self.anomalies.append(f"{step} skipped: {left:.0f} s left before the round deadline, {limit:.0f} s needed")
        return False

    # .............................................................. main path
    def run(self) -> None:
        from rsi.strategy import Notebook, mark_arrivals
        rnd, B = self.rnd, self.B
        core = B.core()
        self.work = workspace(rnd)
        history = self.host("history", rnd.history)
        self.history_ids = [item["id"] for item in history]
        self.platform_history = history
        state_dir = rnd.state_path if rnd.state_path and Path(rnd.state_path).is_dir() else None
        self.rounds = read_log(state_dir)
        self.notebook = Notebook.load(state_dir)
        from rsi.strategy.toolbook import ToolBook
        self.toolbook = ToolBook.load(state_dir)
        from rsi.strategy.arrivals import file_digests, unchanged
        files = file_digests({"train": rnd.data.train_path, "validation": rnd.data.validation_path})
        if self.th.get("quick_confirm", False) and self.quick_confirm(unchanged(state_dir, files)):
            return
        parent_dir = fetch_parent(rnd, self.work)
        self.parent = core.load_model(parent_dir)
        self.parent_dir = parent_dir
        self.task = core.task_info(rnd.task, self.parent.meta)
        train = core.load_rows(Path(rnd.data.train_path), self.task, "train")
        val = core.load_rows(Path(rnd.data.validation_path), self.task, "validation")
        self.train, self.val, self.arrivals = mark_arrivals(train, val, state_dir, files)
        self.tick("loaded")
        if state_dir is None and history:
            self.anomalies.append("round state missing although history exists; all rows treated as stage 0")
        same_stage = [r for r in self.rounds if r.get("stage") == self.arrivals["stage"]]
        if self.arrivals["state_found"] and not self.arrivals["changed"] and same_stage:
            last = same_stage[-1]
            # Threshold stage_retry (default true): the extra experiment round after a stage kept its parent.
            retry = self.retry_info(same_stage) if self.th.get("stage_retry", True) else None
            if retry is not None:
                # The stage's new rows were never adopted: one more experiment round, told what was tried.
                self.experiment(retry=retry)
                return
            follow = self.follow_info(same_stage)
            if follow is not None:
                # The last round improved the model and the stage still has rounds: keep improving the model
                # that will meet the next unseen objects (threshold stage_follow).
                self.experiment(retry=follow)
                return
            options = self.confirm_options(last, self.arrivals["stage"])
            # A brief round that already asked the model (quick_confirm) and got "retrain" goes on to the experiment.
            if getattr(self, "asked", None) is None and self.confirm(options, last) == "parent":
                return
        self.experiment()

    def quick_confirm(self, info: dict | None) -> bool:
        """Threshold quick_confirm: the data files are byte for byte those of the previous round (``info`` from
        arrivals.unchanged) and the stage calls for a brief round (no retry, no follow-up): the round is confirmed
        without reading the rows or the parent model. True when the round ended here; False sends the caller down
        the full path (first round, new data, an experiment round, or the model asking to retrain)."""
        if info is None:
            return False
        same_stage = [r for r in self.rounds if r.get("stage") == info["stage"]]
        if not same_stage:
            return False
        if self.th.get("stage_retry", True) and self.retry_info(same_stage) is not None:
            return False
        if self.follow_info(same_stage) is not None:
            return False
        last = same_stage[-1]
        options = self.confirm_options(last, info["stage"])
        self.arrivals = info
        self.tick("unchanged")
        self.asked = self.confirm(options, last)
        return self.asked == "parent"

    def confirm_options(self, last: dict, stage: int) -> list[str]:
        """The answers a brief (confirmation) round offers the model: "parent", plus "retrain" when the stage's last
        round gained at least weak_gain. Threshold confirm_retrain (default true: as before): "later" offers only
        "parent" while no batch has arrived (stage 0), false offers only "parent" at every stage. The first stage's
        data do not change between its rounds, and a retrain on them measures on the same rows again (rsi-9 round 2
        on the platform: retrain adopted confusion_pair, and batch 3 got 12 errors instead of 7)."""
        options = ["parent"]
        if self.B.finite(last.get("best_gain")) and last["best_gain"] >= self.th["weak_gain"]:
            mode = self.th.get("confirm_retrain", True)
            if mode is True or (mode == "later" and int(stage) >= 1):
                options.append("retrain")
        return options

    @staticmethod
    def retry_info(same_stage: list[dict]) -> dict | None:
        """Same-stage retry: when every round of this stage kept the parent and the last one was an experiment
        (the stage's new rows were never adopted), one more experiment round is allowed; None otherwise."""
        last = same_stage[-1]
        if last.get("kind") != "experiment" or last.get("selected") != "parent":
            return None
        if any(r.get("selected") not in (None, "parent") for r in same_stage) or any(r.get("retry") for r in same_stage):
            return None
        tried = sorted({t for r in same_stage if r.get("kind") == "experiment" for t in r.get("tools") or []
                        if t and t != "plain"})
        return {"after_round": last.get("round"), "tried": tried,
                "note": "same stage, data unchanged, parent kept so far: one retry round; prefer tools not tried"}

    def follow_info(self, same_stage: list[dict]) -> dict | None:
        """Follow-up round (threshold stage_follow, the number of such rounds per stage; 0 = off): when the stage's
        last round was an experiment that adopted a candidate with a gain of at least stage_follow_gain, and that
        round took at most stage_follow_max_s seconds, one more experiment round starts from the new parent. With
        threshold stage_follow_skip_rule the adoption of a rule candidate is left without a follow-up round."""
        limit = int(self.th.get("stage_follow", 0) or 0)
        if limit <= 0:
            return None
        last = same_stage[-1]
        if last.get("kind") != "experiment" or last.get("selected") in (None, "parent"):
            return None
        gain = last.get("gain")
        if not self.B.finite(gain) or gain < float(self.th.get("stage_follow_gain", 0.01)):
            return None
        if sum(1 for r in same_stage if r.get("follow")) >= limit:
            return None
        if self.th.get("stage_follow_skip_rule", False):
            # A rule candidate (threshold rule_candidates) already ran with its validated settings on these rows:
            # fitting it once more on unchanged data adds nothing, so its adoption is not followed up.
            listed = {str(c.get("tool")) for c in self.th.get("rule_candidates") or []}
            if str(last.get("selected") or "").split("[")[0] in listed:
                return None
        cost = last.get("seconds")
        if self.B.finite(cost) and cost > float(self.th.get("stage_follow_max_s", 120)):
            return None
        tried = sorted({t for r in same_stage if r.get("kind") == "experiment" for t in r.get("tools") or []
                        if t and t != "plain"})
        return {"after_round": last.get("round"), "tried": tried, "follow": True, "last_gain": gain,
                "last_selected": last.get("selected"),
                "note": "same stage, data unchanged, the last round improved the model: one more round from the new "
                        "parent; prefer tools not tried yet or a stronger setting of the winner"}

    def confirm(self, options, last) -> str:
        """Brief round for unchanged data: one real call; returns the choice."""
        from rsi.strategy import llm
        rnd = self.rnd
        summary = {"round": rnd.round_index, "stage": self.arrivals["stage"]}
        if self.notebook_on:
            summary["last"] = {k: last.get(k) for k in ("round", "selected", "best_gain")}
        messages = llm.confirm_messages(summary, options, int(self.th["prompt_chars"]))
        call = llm.ask(self.model_call, messages, max_tokens=int(self.th["confirm_tokens"]),
                       max_output_tokens=rnd.max_output_tokens, step="confirm")
        self.calls.append(call)
        reply = call["parsed"] or {k: v for k in ("choice", "reason") if (v := llm.salvage(call["text"], k)) is not None}
        choice = reply.get("choice") if reply.get("choice") in options else "parent"
        if choice != "parent":
            return choice
        reason = str(reply.get("reason") or "").strip() or "model reply had no reason"
        entry = {"round": rnd.round_index, "stage": self.arrivals["stage"], "kind": "confirm",
                 "selected": "parent", "artifact_id": rnd.parent.artifact_id, "best_gain": 0.0,
                 "new_error_after": last.get("new_error_after"), "calls": [call["call_id"]]}
        self.rounds.append(entry)
        state = self.save_state_safely()
        self.finish(rnd.parent.artifact_id,
                    hypothesis="Training and validation data are unchanged, so the current parent remains the best measured model.",
                    change_summary="No training this round; the parent artifact is kept unchanged.",
                    reason=f"Data unchanged since round {last.get('round')}; model reply: {reason}",
                    configuration={"rsi": 1, "round": rnd.round_index, "kind": "confirm", "stage": self.arrivals["stage"],
                                   "options": options, "state": state, "calls": self.call_summary(),
                                   "wall_seconds": getattr(rnd, "wall_seconds", None),
                                   "thresholds": self.effective_thresholds(),
                                   "anomalies": self.anomalies, "timing": self.timing},
                    seed=0)
        return "parent"

    def tool_context(self, report, budget):
        from rsi.core.predictor import Predictor
        tools_mod = self.B.tools()
        predict_fn = None
        if self.parent.extension:
            predict_fn = Predictor(self.parent_dir).predict_x
        try:
            return tools_mod.ToolContext(parent=self.parent, train=self.train, val=self.val, task=self.task,
                                         report=report, budget_s=budget, predict_fn=predict_fn)
        except TypeError:
            return tools_mod.ToolContext(parent=self.parent, train=self.train, val=self.val, task=self.task,
                                         report=report, budget_s=budget)

    def build_plans(self, plan, tools, ctx) -> tuple[list, list[dict]]:
        from rsi.strategy.llm import default_experiment
        from rsi.strategy.race import new_focus_plans
        plans, notes = [], []
        if "plain" in tools:
            plain = tools["plain"].plans(ctx)
            plans.extend(plain[:1])
        experiments = list(plan["experiments"])
        if not self.strategy_on:
            # Threshold strategy_layer false: the model's tool choices are recorded but not trained; only plain and
            # the rule-added new-focus candidates race (always added, no model experiment to deduplicate against).
            notes.append({"status": "strategy layer off", "not_trained": [e["tool"] for e in experiments]})
            experiments = []
        # Rule-added new-focus candidates (threshold new_focus, new_focus_variants): trained right after plain,
        # in their order, before the model's tools.
        try:
            self.focus, focus_info = new_focus_plans(tools, ctx, experiments, self.th)
        except Exception as exc:
            self.focus, focus_info = [], [{"added": False, "source": "new_focus",
                                           "error": f"{type(exc).__name__}: {exc}"[:200]}]
        if self.th.get("new_focus", False):
            notes.extend(dict(info, status="added by rule" if info.get("added") else "not added") for info in focus_info)
        plans.extend(p for _, p in self.focus)
        ruled = self.rule_plans(tools, ctx, experiments, notes)
        plans.extend(ruled)
        if not self.strategy_on:
            return plans, notes
        rule_tools = {p.tool for p in ruled}
        for experiment in experiments:
            short = self.too_few_unseen(experiment["tool"], ctx)
            if short:
                notes.append({"tool": experiment["tool"], "status": "not trained", "why": short})
                continue
            if experiment["tool"] in rule_tools:
                # The rule candidate of the same tool already runs with its validated settings.
                notes.append({"tool": experiment["tool"], "status": "model choice covered by the rule candidate",
                              "model_params": experiment.get("params") or {}})
                continue
            library = getattr(tools[experiment["tool"]], "code", None)
            if library is not None:
                # A model-written library tool: trained later in its isolated child process.
                self.isolated.append((experiment["tool"][len("lib_"):], library, "library", None))
                continue
            try:
                made = tools[experiment["tool"]].plans(ctx, **experiment["params"])
            except Exception as exc:
                made = []
                notes.append({"tool": experiment["tool"], "error": f"{type(exc).__name__}: {exc}"[:200]})
            if not made:
                notes.append({"tool": experiment["tool"], "status": "not applicable"})
            plans.extend(made[:1])
        if len(plans) - len(self.focus) <= 1 and not self.isolated:
            # No usable tool plan: fall back to the toolbox default (spec 5.6).
            for item in default_experiment(ctx.report, tools):
                if item["tool"] not in [e["tool"] for e in experiments] + [p.tool for _, p in self.focus]:
                    made = tools[item["tool"]].plans(ctx)
                    plans.extend(made[:1])
                    notes.append({"tool": item["tool"], "status": "default fallback"})
        return plans, notes

    def too_few_unseen(self, name: str, ctx) -> str | None:
        """Threshold tool_min_unseen ({tool: objects}): a tool listed there is trained only when the validation rows
        hold at least that many objects without training rows, the evidence its candidate is judged on."""
        need = int((self.th.get("tool_min_unseen") or {}).get(name, 0) or 0)
        if need <= 0:
            return None
        have = int(((ctx.report or {}).get("objects") or {}).get("unseen_validation") or 0)
        return None if have >= need else f"{have} unseen validation objects, {need} needed to judge this tool"

    def asymmetric_reported(self) -> bool:
        """True when the platform reports an asymmetric penalty score for this task: its validation summary of the
        parent has a field named like one (nasa / asymmetric), or the round prompt names one."""
        from rsi.strategy.decide import platform_value
        frame = getattr(self.rnd, "frame", None) or {}
        names = [str(k).lower() for k in platform_value(frame.get("current_validation") or {})]
        text = str(getattr(self.rnd, "prompt", "") or "").lower()
        return any("nasa" in n or "asym" in n for n in names) or "nasa" in text

    def rule_plans(self, tools, ctx, experiments, notes) -> list:
        """Rule-added candidates (threshold rule_candidates): [{"tool", "params", "when", "flag"}] with ``when``
        "stage0" (no new rows yet), "arrival" (the round's data carry new rows) or "always", and an optional
        check-up ``flag`` that must be present. They run beside the model's own choices with their validated
        settings (a model experiment naming the same tool is covered by the rule candidate); a missing or
        inapplicable tool is skipped."""
        out = []
        has_new = bool(np.asarray(ctx.train.new, bool).any())
        for item in self.th.get("rule_candidates") or []:
            name, when = str(item.get("tool")), str(item.get("when", "always"))
            if (when == "stage0" and has_new) or (when == "arrival" and not has_new):
                continue
            info = {"tool": name, "source": "rule_candidates", "when": when}
            flag = item.get("flag")              # optional: only when the check-up report carries this flag
            if flag and flag not in ((ctx.report or {}).get("flags") or []):
                notes.append(dict(info, status="not added", why=f"flag {flag} absent"))
                continue
            if name in [p.tool for p in out]:
                notes.append(dict(info, status="not added", why="already added by an earlier rule"))
                continue
            tool = tools.get(name)
            if tool is None:
                notes.append(dict(info, status="not added", why="tool not offered"))
                continue
            short = self.too_few_unseen(name, ctx)
            if short:
                notes.append(dict(info, status="not added", why=short))
                continue
            try:
                made = tool.plans(ctx, **dict(item.get("params") or {}))
            except Exception as exc:
                notes.append(dict(info, status="not added", why=f"{type(exc).__name__}: {exc}"[:160]))
                continue
            if not made:
                notes.append(dict(info, status="not added", why="tool not applicable"))
                continue
            out.append(made[0])
            notes.append(dict(info, status="added by rule", params=item.get("params") or {}))
        return out

    def experiment(self, retry: dict | None = None) -> None:
        from rsi.strategy import choose, decide, diagnose, plan_experiments, race
        from rsi.strategy.decide import check_value
        from rsi.strategy.race import shuffle_seed, summary
        rnd, B, th = self.rnd, self.B, self.th
        core = B.core()
        budget = self.round_budget()
        report = diagnose(self.parent, self.train, self.val, self.task, self.rounds, self.notebook, thresholds=th,
                          budget_s=budget - self.elapsed(), arrivals=self.arrivals,
                          predict_fn=None)
        if retry is not None:
            report["retry"] = retry
        report["asymmetric"] = self.asymmetric_reported()
        self.tick("diagnosed")
        tools, switch_note = self.round_tools()
        self.isolated = []
        plan = plan_experiments(self.model_call, self.prompt_report(report), self.prompt_notebook(), tools,
                                round_index=rnd.round_index, max_output_tokens=rnd.max_output_tokens, thresholds=th,
                                calls=self.calls)
        self.tick("planned")
        self.notebook.cite(plan["notes"], round_index=rnd.round_index, step="plan",
                           choice=[e["tool"] for e in plan["experiments"]])
        race_budget = max(5.0, budget - self.elapsed() - float(th["reserve_s"]))
        ctx = self.tool_context(report, race_budget)
        plans, plan_notes = self.build_plans(plan, tools, ctx)
        plan_notes.insert(0, switch_note)
        self.report = report
        new_tool = self.write_new_tool(report, plan)
        results = race(self.parent, self.train, self.val, self.task, plans, race_budget, thresholds=th,
                       focus=self.focus)
        self.tick("raced")
        isolated = self.run_isolated(new_tool)
        self.isolated_forward(isolated, results[0])
        results.extend(isolated)
        # Spec 5.2 step 9: on a stage switch re-evaluate the best artifact of each earlier stage.
        if self.arrivals["changed"]:
            results.extend(self.history_candidates(results[0].get("hold_data"), results[0]))
        decision = decide(results, report, self.task, th)
        self.tick("decided")
        by_name = {r["name"]: r for r in results}
        self.shrink(decision, by_name)
        self.release_override(decision, by_name)
        submitted = {}
        hypothesis = clip_bytes(plan["hypothesis"])
        for name in decision["submit"]:
            entry = by_name[name]
            try:
                submitted[name] = self.submit(entry, plan, hypothesis, report)
            except Exception as exc:
                if host_lost(self.rnd, exc):
                    raise                    # the host connection is gone: this is the round's first error
                self.anomalies.append(f"export/submit {name}: {type(exc).__name__}: {exc}"[:300])
        self.tick("submitted")
        parent_metric = B.metric_of(B.evaluate(self.parent, self.val, self.task))
        remote_parent = (self.rnd.frame.get("current_validation") or {}) if hasattr(self.rnd, "frame") else {}
        if remote_parent:
            from rsi.strategy.decide import platform_value
            value = platform_value(remote_parent).get(self.task.metric)
            problem = check_value("parent", self.task.metric, parent_metric, value, th)  # a missing value counts
            if problem:
                self.anomalies.append(problem)
        # The rows the decision table ranked by (new or all): each option's vs_parent and the logged gains use them.
        basis = decision.get("basis") or ("all" if decision["tier"] == "mild" else "new")
        options = {n: {"tool": by_name[n].get("tool"), "new": (by_name[n]["metrics"].get("new") or {}).get("metric"),
                       "old": (by_name[n]["metrics"].get("old") or {}).get("metric"),
                       "all": (by_name[n]["metrics"].get("all") or {}).get("metric"),
                       "vs_parent": self.vs_parent(by_name[n], by_name["parent"], basis)}
                   for n in decision["eligible"] if n in by_name}
        if basis == "forward":
            for n, option in options.items():
                fw = by_name[n].get("forward") or {}
                if self.B.finite(fw.get("ratio")):
                    option["unseen_objects"] = {"loss_ratio": round(float(fw["ratio"]), 4), "worst": round(float(fw["worst"]), 3),
                                                "better": f"{fw.get('better')}/{fw.get('objects')}"}
        platform = {"parent_artifact_id": rnd.parent.artifact_id, "metric": self.task.metric,
                    "submitted": submitted,
                    "local": {n: (by_name[n]["metrics"].get("all") or {}).get("metric") for n in submitted},
                    "history": {r["name"]: r["artifact_id"] for r in results if r["kind"] == "history"},
                    "options": options}
        if th.get("choose_call", True):
            final = choose(self.model_call, decision, platform, notebook=self.prompt_notebook(),
                           max_output_tokens=rnd.max_output_tokens, thresholds=th, calls=self.calls,
                           round_index=rnd.round_index)
        else:
            # Threshold choose_call false: no choose call; the decision table's first qualified candidate (after
            # the platform checks of choose) is taken, the round's real call being the plan call.
            final = choose(None, decision, platform, notebook=None, max_output_tokens=rnd.max_output_tokens,
                           thresholds=th, calls=None, round_index=rnd.round_index)
            final["override"], final["raw"] = None, None
            final["choose_call"] = False
        self.tick("chosen")
        self.anomalies.extend(final["anomalies"])
        selected = by_name.get(final["selected"], by_name["parent"])
        # Gains on the basis the decision table ranked by (new or all rows); best_gain over eligible candidates.
        ranks = self.forward_ranks(decision)
        gain = self.gain(selected, by_name["parent"], basis, ranks)
        best_gain = max([self.gain(r, by_name["parent"], basis, ranks) for r in results
                         if r["kind"] == "train" and r["name"] in decision["eligible"]] or [0.0])
        # Avoid-list note: the tools the table blocked or gated this round and why (plain is the control).
        caution = self.notebook.caution(rnd.round_index, [
            (by_name.get(n, {}).get("tool") or n, f"{part} {why}")
            for part in ("blocked", "gated") for n, why in decision[part].items()
            if by_name.get(n, {}).get("tool") != "plain"])
        lesson = final.get("lesson") or {}
        symptom = lesson.get("symptom") or (",".join(report["flags"]) or "no flags") + f"; {decision['tier']} drift"
        action = lesson.get("action") or (selected.get("tool") or selected["name"])
        effect = (lesson.get("effect") or "") + f" measured {self.task.metric} gain {gain:+.1%} vs parent"
        note = self.notebook.add(symptom, action, effect, gain=gain, round_index=rnd.round_index,
                                 stage=self.arrivals["stage"], source="model" if final.get("lesson") else "program",
                                 flags=report["flags"])
        self.adopt(selected, new_tool, report, gain)
        self.notebook.cite(final["notes"], round_index=rnd.round_index, step="choose", choice=final["selected"])
        self.notebook.settle(rnd.round_index, {"selected": final["selected"], "gain": round(gain, 4)})
        entry = {"round": rnd.round_index, "stage": self.arrivals["stage"], "kind": "experiment",
                 "tier": decision["tier"], "evidence": decision["evidence"], "flags": report["flags"],
                 "tools": [r.get("tool") for r in results if r["kind"] == "train"],
                 "selected": final["selected"], "artifact_id": final["artifact_id"], "best_gain": round(best_gain, 4),
                 "gain": round(gain, 4), "gain_basis": basis, "new_error_after": selected["error"].get("new"),
                 "seconds": round(self.elapsed(), 1),
                 **({} if retry is None else {"follow": True} if retry.get("follow") else {"retry": True}),
                 "notes_cited": list(dict.fromkeys(plan["notes"] + final["notes"])), "note_added": note,
                 "calls": [c["call_id"] for c in self.calls]}
        self.rounds.append(entry)
        state = self.save_state_safely()
        steps = None
        if selected.get("trained") is not None:
            steps = [int(self.parent.meta.get("steps", 0)), int(selected["trained"].state.meta.get("steps", 0))]
        if final["selected"] == "parent":
            change = "Kept the parent artifact; no candidate was selected this round."
        elif selected["kind"] == "history":
            change = f"Selected earlier artifact {final['artifact_id']} after re-evaluation on the new stage's validation rows."
        else:
            change = (f"Continued training from parent {rnd.parent.checkpoint_sha256[:19]} with tool {selected['tool']} "
                      f"params {json.dumps(clean(selected.get('params') or {}), sort_keys=True)[:600]}; steps {steps}.")
            change += heads_note(selected.get("trained"))
        head = (f"Decision table ({decision['tier']} tier, {decision['evidence']} evidence): eligible {decision['eligible']}, "
                f"blocked {list(decision['blocked'])}. ")
        measured = self.measured_line(selected, by_name["parent"], basis) if final["selected"] != "parent" else ""
        if measured:
            head += measured + " "  # the program's measurement behind the logged gain, ahead of the model's words
        head += "Model choice: "
        tail = f" Program override: {final['override']}." if final.get("override") else ""
        # Within the record limit only the model's free text is shortened.
        room = TEXT_LIMIT - len((head + tail).encode("utf-8"))
        reason = head + clip_bytes(final["reason"], max(room, 40)) + tail
        configuration = {
            "rsi": 1, "round": rnd.round_index, "kind": "experiment", "stage": self.arrivals["stage"],
            "selected": final["selected"], "artifact_id": final["artifact_id"], "plan_source": plan["source"],
            "experiments": plan["experiments"], "plan_notes": plan_notes, "notes_cited": entry["notes_cited"],
            "note_added": note, "caution": caution, "gain": round(gain, 4), "best_gain": round(best_gain, 4),
            "gain_basis": basis, "retry": retry, "override": final.get("override"), "salvaged": final.get("salvaged"),
            **({"choose_call": False} if final.get("choose_call") is False else {}),
            "choose_reply": final.get("raw"), "anomalies": self.anomalies,
            "decision": {k: decision.get(k) for k in ("tier", "tier_reasons", "rank_basis", "rank_reason", "evidence", "eligible", "blocked", "gated",
                                                  "weak_support_required", "no_holdout", "old_allowance",
                                                  "disqualified", "submit", "shrink", "forward", "ranks",
                                                  "release_override")},
            "tails": {row["name"]: row["tail"] for row in decision.get("table", []) if row.get("tail")},
            "thresholds": self.effective_thresholds(),
            "report": {k: report.get(k) for k in ("rows", "flags", "drift_ratio", "novelty", "parent", "new_rows", "target", "seconds")},
            "results": [summary(r) for r in results], "platform": {n: s.get("platform_metric") for n, s in submitted.items()},
            "calls": self.call_summary(), "state": state, "timing": self.timing,
            "new_tool": None if new_tool is None else {k: new_tool.get(k) for k in (
                "name", "hypothesis", "code_sha256", "code", "problems", "outcome", "adopted", "call_id", "repair")},
            "library": sorted(self.toolbook.tools),
            **({"new_tool_skipped": self.new_tool_skipped} if self.new_tool_skipped else {}),
            "wall_seconds": getattr(rnd, "wall_seconds", None), "round_budget_s": round(self.round_budget(), 3),
            **({"time_skips": self.time_skips} if self.time_skips else {}),
        }
        # The seed training actually shuffled with (the plan's seed, else the parent's own seed).
        seed = shuffle_seed(selected.get("plan"), self.parent) if selected.get("plan") is not None else 0
        self.finish(final["artifact_id"], hypothesis=hypothesis, change_summary=change, reason=reason,
                    configuration=configuration, seed=seed)

    def release_override(self, decision, by_name) -> None:
        """Threshold prior_release_override (default off): the round in which a masked class is back.

        The parent masks a class (view heads with prior_classes "vanished", factor below 1) and the decision table
        keeps the parent, while trained candidates of this round let the class go again (their view_heads record
        reads "released" for it; with refresh_heads every candidate carries the refit). Keeping the parent would
        keep the class out of every prediction from now on, so the measured candidate with the best new-row reading
        is taken instead: the old-row and weak-evidence gates do not apply to this choice (the old rows change
        because the class is predicted again). Recorded as ``decision["release_override"]``."""
        if not self.th.get("prior_release_override", False) or decision.get("eligible"):
            return
        ext = getattr(self.parent, "extension", None)
        spec = (ext or {}).get("spec", {}).get("view") or {}
        if not spec.get("prior") or ext["fixed"].get("view_prior") is None:
            return
        classes = list(self.parent.meta.get("classes") or [])
        factors = np.asarray(ext["fixed"]["view_prior"], dtype=np.float64)
        masked = {classes[i] for i in np.flatnonzero(factors < 1.0) if i < len(classes)}
        if not masked:
            return
        picks = []
        for order, entry in enumerate(by_name.values()):
            if entry.get("kind") != "train" or not entry.get("ok") or not entry.get("qualified"):
                continue
            if entry["name"] in (decision.get("disqualified") or {}):
                continue
            new = (entry.get("error") or {}).get("new")
            trained = entry.get("trained")
            if not self.B.finite(new) or trained is None:
                continue
            record = next((h for h in reversed(getattr(trained, "history", None) or [])
                           if isinstance(h, dict) and h.get("post") == "view_heads"), None)
            states = ((record or {}).get("prior") or {}).get("classes") or {}
            released = sorted(c for c in masked if (states.get(c) or {}).get("state") == "released")
            if released:
                picks.append((float(new), float((entry.get("loss") or {}).get("all") or 0.0), order, entry["name"], released))
        if not picks:
            return
        new, _, _, name, released = min(picks)
        bypassed = {part: why for part in ("blocked", "gated") for n, why in (decision.get(part) or {}).items() if n == name}
        decision["release_override"] = {
            "selected": name, "released": released, "new_error": round(new, 6),
            "parent_new_error": (by_name.get("parent", {}).get("error") or {}).get("new"),
            "bypassed": bypassed, "candidates": sorted(p[3] for p in picks),
            "why": "the parent masks " + ", ".join(released) + ", which this stage's rows hold at scale again"}
        decision["eligible"], decision["submit"], decision["top"] = [name], [name], name

    def shrink(self, decision, by_name) -> None:
        """Weak evidence: submit the parent-candidate interpolation whose ratio the training holdout picks."""
        from rsi.core.types import Trained
        from rsi.strategy.race import measure
        from rsi.strategy.shrink import shrink_candidate
        levels = self.th.get("shrink_evidence", ["weak"])
        if decision["evidence"] not in levels or not self.th.get("weak_shrink", True):
            return
        for name in decision["submit"]:
            entry = by_name[name]
            info = shrink_candidate(entry, by_name["parent"], self.parent, self.val, self.task, self.th)
            state = info.pop("state")
            decision["shrink"][name] = info
            if not info["ok"] or info["alpha"] == 1.0:
                continue
            entry["unshrunk"] = {k: entry.get(k) for k in ("metrics", "error")}
            trained = entry["trained"]
            entry["trained"] = Trained(state=state, history=trained.history, seconds=trained.seconds,
                                       steps_added=trained.steps_added)
            entry.update(measure(state, self.val, self.task))
            entry["params"] = dict(entry.get("params") or {}, shrink_alpha=info["alpha"])

    # .............................................................. new tools (spec 5.5)
    def write_new_tool(self, report, plan) -> dict | None:
        """Third call when the check-up triggers a new tool and the per-run cap allows it."""
        from rsi.strategy.llm import write_tool
        from rsi.strategy.toolbook import code_digest
        if not report.get("new_tool_trigger"):
            return None
        if not self.strategy_on:
            self.anomalies.append("new tool triggered but the strategy layer is off (strategy_layer false)")
            return None
        if int(self.th["max_new_tools"]) <= 0:
            self.anomalies.append("new tool triggered but model-written tools are off (max_new_tools 0)")
            return None
        if not self.toolbook.can_write(self.th["max_new_tools"]):
            self.anomalies.append("new tool triggered but the per-run limit is reached")
            return None
        unranked = self.unrankable_new_tool(report)
        if unranked:
            # Threshold new_tool_unrankable_skip: the decision table could only disqualify the tool this round.
            self.new_tool_skipped = unranked
            return None
        tried = [f"{r.get('round')}:{','.join(t for t in r.get('tools', []) if t)}:{r.get('best_gain')}"
                 for r in self.rounds if r.get("kind") == "experiment"]
        if not self.notebook_on:
            tried = []  # earlier attempts are history-derived notes
        if not self.time_allows("new tool"):
            return None
        written = write_tool(self.model_call, self.prompt_report(report), tried=tried,
                             max_output_tokens=self.rnd.max_output_tokens,
                             thresholds=self.th, calls=self.calls)
        written["name"] = self.toolbook.unique_name(written["name"])
        written["code_sha256"] = code_digest(written["code"])
        written["call_id"] = written["call"]["call_id"]
        written["code"] = written["code"][:int(self.th["new_tool_max_chars"]) + 1]
        cut = [p for p in written["problems"] if "not closed" in p or "token limit" in p]
        if cut or not written["code"]:
            # An incomplete reply is never run: the code is known to be cut off.
            written["outcome"] = {"name": "new_" + written["name"], "ok": False, "qualified": False,
                                  "checks": written["problems"] or ["empty code"], "seconds": 0.0,
                                  "error_text": "parse: " + "; ".join(written["problems"] or ["empty code"])}
        else:
            self.isolated.append((written["name"], written["code"], "new", written))
        return written

    def unrankable_new_tool(self, report) -> str | None:
        """Threshold new_tool_unrankable_skip (default off): the reason a new tool written this round could not be
        ranked, else None.

        Under rank_forward the decision table ranks a trained candidate by its probe-object measurement
        (rsi.strategy.decide.forward_rank) whenever the parent has probe objects, and it disqualifies an entry
        without one ("no probe-object measurement"). The isolated run of a model-written tool is measured on the
        validation rows without the probe (rsi.strategy.toolbook.isolated_entry), so in such a round the tool can
        never be eligible: the code call and the isolated run are left out. The check-up report holds the same probe
        count the race uses (``objects.unseen_validation``). Threshold isolated_forward lifts the condition, since
        it gives the isolated entries the probe measurement."""
        th = self.th
        if not th.get("new_tool_unrankable_skip", False) or th.get("isolated_forward", False):
            return None
        if not (th.get("rank_forward", False) and th.get("forward_probe", False)):
            return None
        unseen = int(((report or {}).get("objects") or {}).get("unseen_validation") or 0)
        if unseen <= 0:
            return None
        return (f"new tool not written: the decision table ranks by {unseen} probe objects this round and an "
                f"isolated run carries no probe measurement (threshold new_tool_unrankable_skip)")

    def isolated_forward(self, entries: list[dict], parent_entry: dict) -> None:
        """Threshold isolated_forward (default off): measure the isolated runs of model-written tools on the probe
        objects as the race measures its own candidates (``measure`` with the probe, then ``add_forward``), so the
        forward ranking can judge them instead of disqualifying them. Changes the decision when such a tool runs."""
        if not self.th.get("isolated_forward", False):
            return
        from rsi.strategy.race import add_forward, measure
        probe = parent_entry.get("probe_info")
        if not probe or not probe.get("objects"):
            return
        for entry in entries:
            trained = entry.get("trained")
            if not entry.get("ok") or trained is None:
                continue
            entry.update(measure(trained.state, self.val, self.task, probe=probe))
            add_forward(entry, parent_entry, self.task, probe)

    def safe_isolated(self, name, code, source) -> dict:
        """Run one model-written tool; any failure becomes a disqualified entry with its reason."""
        from rsi.strategy.toolbook import isolated_entry
        try:
            return isolated_entry(name, code, source, self.parent, self.parent_dir, self.train, self.val, self.task,
                                  self.work, self.th)
        except Exception as exc:
            if host_lost(self.rnd, exc):
                raise
            label = ("new_" if source == "new" else "lib_") + name
            return {"name": label, "kind": "train", "tool": label, "source": source, "ok": False, "qualified": False,
                    "checks": [f"{type(exc).__name__}: {exc}"[:300]], "seconds": 0.0,
                    "error_text": f"harness: {type(exc).__name__}: {exc}"[:300]}

    def run_isolated(self, written) -> list[dict]:
        """Isolated runs of this round's model-written tools. A new tool that fails its static check or its
        isolated run gets one repair call (error summary plus the code); the repaired code is run once."""
        from rsi.strategy.llm import repair_tool
        from rsi.strategy.toolbook import code_digest
        out = []
        for name, code, source, record in self.isolated:
            if not self.time_allows(f"isolated run {name}"):
                label = ("new_" if source == "new" else "lib_") + name
                entry = {"name": label, "kind": "train", "tool": label, "source": source, "ok": False, "qualified": False,
                         "checks": [], "seconds": 0.0, "error_text": "skipped: round time"}
                out.append(entry)
                if record is not None:
                    record["outcome"] = {k: entry.get(k) for k in ("name", "ok", "qualified", "checks", "seconds", "error_text")}
                    record["entry_name"] = entry["name"]
                continue
            entry = self.safe_isolated(name, code, source)
            stage = (entry.get("isolation") or {}).get("stage")
            if (record is not None and not entry.get("ok") and stage in ("static", "run")
                    and self.time_allows(f"repair call {name}")):
                try:
                    fixed = repair_tool(self.model_call, self.report, code, entry.get("error_text") or "",
                                        max_output_tokens=self.rnd.max_output_tokens, thresholds=self.th,
                                        calls=self.calls)
                except Exception as exc:
                    if host_lost(self.rnd, exc):
                        raise
                    fixed = {"code": "", "problems": [f"repair call failed: {type(exc).__name__}"], "call": {}}
                cut = [p for p in fixed["problems"] if "not closed" in p or "token limit" in p]
                record["repair"] = {"call_id": fixed["call"].get("call_id"), "problems": fixed["problems"],
                                    "first_error": entry.get("error_text"), "code": fixed["code"][:4000],
                                    "code_sha256": code_digest(fixed["code"]) if fixed["code"] else None}
                if fixed["code"] and not cut:
                    second = self.safe_isolated(name, fixed["code"][:int(self.th["new_tool_max_chars"]) + 1], source)
                    record["repair"]["outcome"] = {k: second.get(k) for k in ("ok", "qualified", "checks", "error_text")}
                    if second.get("ok"):
                        record["code"], record["code_sha256"] = fixed["code"], record["repair"]["code_sha256"]
                        second["params"] = dict(second.get("params") or {}, repaired=True)
                    entry = second
            out.append(entry)
            if record is not None:
                record["outcome"] = {k: entry.get(k) for k in ("name", "ok", "qualified", "checks", "seconds", "error_text")}
                record["entry_name"] = entry["name"]
        if written is not None:
            attempt = {k: written.get(k) for k in ("name", "hypothesis", "code_sha256", "code", "problems", "call_id",
                                                   "repair")}
            attempt.update(round=self.rnd.round_index, outcome=written.get("outcome"))
            self.toolbook.record(attempt)
        self.tick("isolated")
        return out

    def adopt(self, selected, written, report, gain) -> None:
        """A new tool that won under the decision table and was launched joins the library."""
        if written is not None:
            written["adopted"] = selected.get("name") == written.get("entry_name")
            if written["adopted"]:
                self.toolbook.adopt(written["name"], written["code"], written["hypothesis"], report["flags"],
                                    self.rnd.round_index, gain)
        if selected.get("source") == "library":
            self.toolbook.win(selected["name"][len("lib_"):])

    @staticmethod
    def gain_rows(entry, parent, basis) -> str:
        """The rows ``gain`` compares: "new" for basis new when both sides have a new-row value, else "all"."""
        if basis == "forward" and (entry.get("forward") or {}).get("ratio") is not None:
            return "forward"
        key = "new" if basis == "new" else "all"
        if entry.get("loss", {}).get(key) is None or parent.get("loss", {}).get(key) is None:
            return "all"
        return key

    def forward_ranks(self, decision) -> dict | None:
        """Threshold gain_forward_rank (default off): the decision table's ranking values when it ranked by the
        probe objects combined with the new-row term (forward basis, new validation rows); None otherwise."""
        if not self.th.get("gain_forward_rank", False) or decision.get("basis") != "forward":
            return None
        if not (decision.get("forward") or {}).get("new_rows"):
            return None
        return dict(decision.get("ranks") or {})

    def gain(self, entry, parent, basis, ranks=None) -> float:
        """Relative improvement of the primary metric over the parent on ``basis`` rows ("new" or "all"),
        all rows when the new rows have no value. Basis "forward": one minus the mean candidate/parent loss
        ratio over the probe objects (validation objects without a training row). With ``ranks`` (threshold
        gain_forward_rank, an arrival round ranked by the probe objects and the new-row term) a ranked entry's
        gain is one minus its ranking value (parent = 1), the figure the decision table compared."""
        if ranks is not None and entry.get("name") in ranks and self.B.finite(ranks[entry["name"]]):
            return float(1.0 - ranks[entry["name"]])
        key = self.gain_rows(entry, parent, basis)
        if key == "forward":
            ratio = float(entry["forward"]["ratio"])
            return float(1.0 - ratio) if np.isfinite(ratio) else 0.0
        r = self.B.rel(entry.get("loss", {}).get(key), parent.get("loss", {}).get(key))
        return 0.0 if r is None or not np.isfinite(r) else float(-r)

    def metric_pair(self, entry, parent, key) -> tuple[str, str] | None:
        """(parent, entry) primary metric on ``key`` rows as text; None when one is missing."""
        values = [((e.get("metrics") or {}).get(key) or {}).get("metric") for e in (parent, entry)]
        return tuple(number(v) for v in values) if all(self.B.finite(v) for v in values) else None

    def vs_parent(self, entry, parent, basis) -> str | None:
        """The logged gain and its rows for the choice prompt (the options carry the metric values), e.g.
        "+51.3% new"; None when a value is missing."""
        rows = self.gain_rows(entry, parent, basis)
        if rows == "forward":
            return f"{self.gain(entry, parent, basis) + 0.0:+.1%} unseen objects"
        if self.metric_pair(entry, parent, rows) is None:
            return None
        return f"{self.gain(entry, parent, basis) + 0.0:+.1%} {rows}"

    def measured_line(self, entry, parent, basis) -> str:
        """The same numbers for the record reason: "Measured on new rows: macro_f1 0.520 -> 0.787 (gain +51.3% vs
        parent); all rows 0.935 -> 0.961."; empty when a value is missing."""
        rows = self.gain_rows(entry, parent, basis)
        if rows == "forward":
            fw = entry["forward"]
            line = (f"Measured on {fw.get('objects')} validation objects without training rows: mean {self.task.metric} "
                    f"loss ratio {float(fw['ratio']):.3f} vs parent (gain {self.gain(entry, parent, basis) + 0.0:+.1%}, "
                    f"{fw.get('better')} objects better, worst x{float(fw['worst']):.2f})")
            both = self.metric_pair(entry, parent, "all")
            return line + (f"; all rows {both[0]} -> {both[1]}" if both else "") + "."
        pair = self.metric_pair(entry, parent, rows)
        if pair is None:
            return ""
        line = (f"Measured on {rows} rows: {self.task.metric} {pair[0]} -> {pair[1]} "
                f"(gain {self.gain(entry, parent, basis) + 0.0:+.1%} vs parent)")
        both = self.metric_pair(entry, parent, "all") if rows != "all" else None
        return line + (f"; all rows {both[0]} -> {both[1]}" if both else "") + "."

    def history_candidates(self, hold_data=None, parent_entry=None) -> list[dict]:
        from rsi.core.predictor import Predictor
        from rsi.strategy.race import history_entry
        known = {item.get("artifact_id") for item in self.rnd.artifacts}
        best = {}
        for record in self.rounds:
            if record.get("stage") is not None and record.get("artifact_id"):
                best[record["stage"]] = record["artifact_id"]
        picks = [a for a in reversed(list(best.values())) if a in known and a != self.rnd.parent.artifact_id]
        out = []
        for artifact_id in list(dict.fromkeys(picks))[:2]:
            try:
                folder = self.host("restore_artifact", restore, self.rnd, artifact_id, self.work,
                                   meta={"artifact": artifact_id})
                out.append(history_entry(f"history:{artifact_id}", artifact_id, Predictor(folder), self.val, self.task,
                                         hold_data, parent_entry))
            except Exception as exc:
                if host_lost(self.rnd, exc):
                    raise
                self.anomalies.append(f"restore {artifact_id}: {type(exc).__name__}: {exc}"[:300])
        return out

    def submit(self, entry, plan, hypothesis, report) -> dict:
        from rsi.strategy.race import shuffle_seed
        core = self.B.core()
        out = self.work / ("candidate-" + entry["name"].replace("+", "x").replace("[", "-").replace("]", ""))
        val_before = self.B.compact(self.B.evaluate(self.parent, self.val, self.task))
        exported = core.export(entry["trained"], out, parent=self.parent, plan=entry["plan"],
                               inputs={"train_path": str(self.rnd.data.train_path),
                                       "validation_path": str(self.rnd.data.validation_path),
                                       "train_rows": len(self.train.ids), "validation_rows": len(self.val.ids),
                                       "new_train_rows": int(np.sum(self.train.new)), "stage": self.arrivals["stage"]},
                               val_before=val_before, val_after=entry["metrics"]["all"])
        change = clip_bytes(f"Candidate {entry['name']}: tool {entry['tool']} from parent "
                            f"{self.rnd.parent.checkpoint_sha256[:19]}, params "
                            f"{json.dumps(clean(entry.get('params') or {}), sort_keys=True)[:1500]}")
        from rsi.strategy.race import plan_switches
        configuration = fit_config({"rsi": 1, "round": self.rnd.round_index, "candidate": entry["name"],
                                    "tool": entry["tool"], "params": entry.get("params"),
                                    "switches": plan_switches(entry.get("plan")),
                                    "local": entry["metrics"], "files": exported.get("checkpoint_paths")})
        reply = self.host("submit_candidate", self.rnd.submit_candidate, out, meta={"candidate": entry.get("name")},
                          hypothesis=hypothesis, change_summary=change, configuration=configuration,
                          seed=shuffle_seed(entry["plan"], self.parent),
                          checkpoint_paths=declared_files(out, exported["checkpoint_paths"]),
                          code_paths=[], predict_argv=PREDICT_ARGV)
        return {"artifact_id": reply["artifact_id"], "summary": reply.get("summary")}

    # .............................................................. ending
    def save_state_safely(self):
        try:
            return self.host("save_state", save_state, self.rnd, self.work, self.arrivals, self.notebook, self.rounds,
                              getattr(self, "toolbook", None))
        except Exception as exc:
            if host_lost(self.rnd, exc):
                raise
            self.anomalies.append(f"state save: {type(exc).__name__}: {exc}"[:300])
            return None

    def effective_thresholds(self) -> dict:
        """Thresholds in force this round, with the override file (path and digest) when RSI_THRESHOLDS is set."""
        values = {k: v for k, v in self.th.items() if k != "_override"}
        return {"values": values, "override": self.th.get("_override")}

    def call_summary(self) -> list[dict]:
        return [{k: c.get(k) for k in ("call_id", "step", "seconds", "chars", "max_tokens", "finish_reason")}
                for c in self.calls]

    def finish(self, artifact_id, *, hypothesis, change_summary, reason, configuration, seed) -> None:
        self.host("finish", self.rnd.finish, meta={"selected": artifact_id}, selected_artifact_id=artifact_id,
                  hypothesis=clip_bytes(hypothesis), change_summary=clip_bytes(change_summary), reason=clip_bytes(reason),
                  configuration=fit_config(configuration), seed=int(seed),
                  history_ids=list(self.history_ids), model_call_ids=list(self.rnd.call_ids))

    def fallback(self, exc) -> None:
        """Spec 5.6: keep the parent; make sure the round still has one real model call."""
        from rsi.strategy import llm
        rnd = self.rnd
        self.anomalies.append(f"round: {type(exc).__name__}: {exc}"[:400])
        if not rnd.call_ids:
            messages = llm.confirm_messages({"round": rnd.round_index, "event": "training failed; parent kept"},
                                            ["parent"], int(self.th["prompt_chars"]))
            try:
                call = llm.ask(self.model_call, messages, max_tokens=int(self.th["confirm_tokens"]),
                               max_output_tokens=rnd.max_output_tokens, step="fallback")
                self.calls.append(call)
            except Exception as again:
                if host_lost(rnd, again):
                    raise exc from again     # the host connection is gone: the round's first error is the cause
                self.anomalies.append(f"fallback model call: {type(again).__name__}: {again}"[:300])
        if not rnd.call_ids:
            # The SDK's finish refuses a round without a real model call (MODEL_CALL_REQUIRED), which would hide the
            # round's first error behind its own: that error ends the round as it is.
            log(f"round {rnd.round_index} ends without a model call; first error: {type(exc).__name__}: {exc}"[:600])
            raise exc
        if not self.history_ids:
            try:
                self.history_ids = [item["id"] for item in self.host("history", rnd.history)]
            except Exception:
                self.history_ids = []
        last = self.calls[-1] if self.calls else {}
        self.finish(rnd.parent.artifact_id,
                    hypothesis="The round could not be completed; keeping the parent is the safe outcome.",
                    change_summary="No candidate; the parent artifact is kept because of an error during the round.",
                    reason="Parent kept after an error: " + self.anomalies[-1] +
                           (f" Model reply: {' '.join((last.get('text') or '').split())[:300]}" if last else ""),
                    configuration={"rsi": 1, "round": rnd.round_index, "kind": "fallback", "anomalies": self.anomalies,
                                   "wall_seconds": getattr(rnd, "wall_seconds", None),
                                   "thresholds": self.effective_thresholds(),
                                   "calls": self.call_summary(), "timing": self.timing}, seed=0)


HOST_LOST = ("RPC_OUTCOME_UNKNOWN", "ROUND_FINISHED", "RPC_MISMATCH", "HOST_STREAM_CLOSED")


def host_lost(rnd, exc) -> bool:
    """The host connection cannot carry another request: an error code of the SDK's RPC layer, or the SDK's own
    flag that a request went out without its reply (contest_harness.round: _rpc and finish set _outcome_unknown
    before writing and clear it only on a matching reply). Any further call would only raise
    RPC_OUTCOME_UNKNOWN and hide the first error."""
    return getattr(exc, "code", "") in HOST_LOST or bool(getattr(rnd, "_outcome_unknown", False))


def train(rnd) -> None:
    run = RoundRun(rnd)
    try:
        run.run()
    except Exception as exc:
        if host_lost(rnd, exc):
            raise                            # the original error and its code, unchanged
        traceback.print_exc(file=sys.stderr)
        if rnd._finished:
            raise
        run.fallback(exc)


# ---------------------------------------------------------------- prediction

_PREDICTORS: dict = {}


def predict(sample, model_dir):
    key = str(model_dir)
    predictor = _PREDICTORS.get(key)
    if predictor is None:
        from rsi.core.predictor import Predictor
        predictor = _PREDICTORS[key] = Predictor(Path(model_dir))
    return predictor.predict_inputs(sample.inputs)
