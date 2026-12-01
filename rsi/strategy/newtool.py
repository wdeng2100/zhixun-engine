"""New-tool isolation (spec 5.5): static check, isolated child process, automatic checks, caps.

A new tool is the source of one function

    def train_tool(parent, train, api):   # -> Trained
        ...

``parent`` is the parent ModelState, ``train`` the training Dataset (the child never receives
validation rows), ``api`` exposes the public training interface (``api.train``, ``api.TrainPlan``,
``api.BranchSpec``, ``api.np``). ``api.train`` checks the plan before training starts: it must be a
TrainPlan without a structure change of a tool in thresholds ``disabled_tools`` (``plan_problem``); the
automatic checks after the run repeat that on the output (``structure_problems``).
The code runs in a separate Python process with a wall-clock limit,
a memory limit (POSIX ``RLIMIT_AS``; not available on Windows) and its own temporary directory;
the main process waits for it with ``subprocess.run(timeout=...)``. Model calls never get such
limits -- only this child does.

Status: interface, static check, child runner and automatic checks are implemented and tested;
the round loop does not yet ask the model to write tools (``plan["new_tool"]`` is recorded only).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ALLOWED_IMPORTS = {"math", "numpy", "torch", "rsi.core", "rsi.core.types", "rsi.core.weights"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input",
                   "breakpoint", "getattr", "setattr", "delattr", "memoryview", "help"}
FORBIDDEN_MODULE_ROOTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "importlib", "ctypes",
                          "multiprocessing", "threading", "pickle", "builtins", "io", "urllib", "http"}


@dataclass
class ToolLimits:
    max_chars: int = 4000
    timeout_s: float = 60.0
    memory_mb: int = 1024
    max_tools_per_run: int = 2


@dataclass
class ToolOutcome:
    ok: bool
    stage: str                      # "static" | "run" | "checks" | "done"
    problems: list = field(default_factory=list)
    seconds: float = 0.0
    out_dir: str | None = None
    stderr: str = ""

    def to_dict(self):
        return asdict(self)


def static_check(code: str, limits: ToolLimits | None = None) -> list[str]:
    """Problems found without running the code (length, syntax, imports, forbidden names)."""
    limits = limits or ToolLimits()
    problems = []
    if len(code) > limits.max_chars:
        problems.append(f"code longer than {limits.max_chars} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return problems + [f"syntax error: {exc.msg} (line {exc.lineno})"]
    defined = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name not in ALLOWED_IMPORTS:
                    problems.append(f"import not allowed: {name}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES | FORBIDDEN_MODULE_ROOTS:
            problems.append(f"name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"dunder attribute not allowed: {node.attr}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append("global/nonlocal not allowed")
        elif isinstance(node, ast.FunctionDef) and node.name == "train_tool":
            defined = len(node.args.args) == 3
    if not defined:
        problems.append("missing def train_tool(parent, train, api)")
    return sorted(set(problems))


def plan_problem(plan, disabled) -> str | None:
    """Why a model-written tool may not train ``plan`` under ``disabled`` (thresholds disabled_tools), else None:
    widen > 0 with widen disabled, any branch with branch disabled, BranchSpec derived inputs (derived,
    derived_columns) with derived_branch disabled, regime inputs (regime_columns, regime_cells) with regime_branch
    disabled. The toolbox drops those tools from the menu; this keeps generated code from bringing them back."""
    off = {str(n) for n in disabled or ()}
    if "widen" in off and plan.widen != 0:
        return f"widen={plan.widen!r} is not allowed: tool 'widen' is disabled in this configuration; use widen=0"
    spec = plan.branch
    if spec is None:
        return None
    if "branch" in off:
        return "branch=BranchSpec(...) is not allowed: tool 'branch' is disabled in this configuration; use branch=None"
    if "derived_branch" in off and (getattr(spec, "derived", None) or getattr(spec, "derived_columns", None)):
        return ("BranchSpec derived inputs (derived, derived_columns) are not allowed: tool 'derived_branch' is "
                "disabled in this configuration")
    if "regime_branch" in off and (getattr(spec, "regime_columns", None) or getattr(spec, "regime_cells", False)):
        return ("BranchSpec regime inputs (regime_columns, regime_cells) are not allowed: tool 'regime_branch' is "
                "disabled in this configuration")
    return None


def structure_problems(state, parent, disabled) -> list[str]:
    """Automatic check of a model-written tool's output: no structure that ``disabled`` (thresholds disabled_tools)
    switches off was added to the parent -- more trunk hidden units (widen), a residual branch (branch), branch
    derived inputs (derived_branch) or regime inputs (regime_branch). A branch continued from the parent adds nothing."""
    off = {str(n) for n in disabled or ()}
    problems = []
    hidden, before = state.meta.get("hidden"), parent.meta.get("hidden")
    if "widen" in off and isinstance(hidden, int) and isinstance(before, int) and hidden > before:
        problems.append(f"trunk widened from {before} to {hidden} hidden units although tool 'widen' is disabled")
    old = ((parent.extension or {}).get("spec") or {}).get("branch") or {}
    new = ((state.extension or {}).get("spec") or {}).get("branch") or {}
    if "branch" in off and new and not old:
        problems.append("residual branch added although tool 'branch' is disabled")
    for tool, keys, what in (("derived_branch", ("derived", "derived_columns"), "derived"),
                             ("regime_branch", ("regime_columns",), "regime")):
        if tool in off and any(new.get(k) and new.get(k) != old.get(k) for k in keys):
            problems.append(f"branch {what} inputs added although tool '{tool}' is disabled")
    return problems


def tool_api(disabled=()):
    """The ``api`` object a model-written tool receives in its child process. ``api.train`` raises ValueError before
    training starts when the plan is not a TrainPlan or ``plan_problem`` objects; rsi.core.train then checks the
    plan's fields."""
    import types
    import rsi.core as core
    from rsi.core.types import BranchSpec, TrainPlan
    disabled = [str(n) for n in disabled or ()]

    def train(parent, rows, plan):
        if not isinstance(plan, TrainPlan):
            raise ValueError(f"plan must be api.TrainPlan(...); got {type(plan).__name__}")
        problem = plan_problem(plan, disabled)
        if problem:
            raise ValueError(problem)
        return core.train(parent, rows, plan)
    return types.SimpleNamespace(train=train, TrainPlan=TrainPlan, BranchSpec=BranchSpec, np=np)


CHILD = r'''
import json, sys
config = json.loads(sys.argv[1])
for path in config["sys_path"]:
    if path not in sys.path:
        sys.path.append(path)
if config.get("memory_mb"):
    try:
        import resource
    except ImportError:
        resource = None          # no resource module (Windows development machine): run without the limit
    if resource is not None:
        try:
            limit = int(config["memory_mb"]) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ValueError, OSError) as exc:
            # A platform with the module that refuses the limit: this optional tool does not run unlimited.
            raise SystemExit(f"MemoryLimitError: could not set the memory limit ({exc})")
import numpy as np
from rsi.core import load_model, export
from rsi.core.types import Dataset, TrainPlan, Trained
from rsi.strategy.newtool import tool_api
parent = load_model(config["parent_dir"])
with np.load(config["train_npz"], allow_pickle=False) as d:
    train = Dataset(x=d["x"], y=d["y"], ids=[str(i) for i in d["ids"]], new=d["new"], group=d["group"], role="train")
api = tool_api(config.get("disabled_tools") or [])
scope = {"__builtins__": __builtins__}
exec(compile(open(config["code"], encoding="utf-8").read(), "new_tool.py", "exec"), scope)
result = scope["train_tool"](parent, train, api)
if not isinstance(result, Trained):
    raise TypeError("train_tool must return rsi.core.types.Trained")
export(result, config["out_dir"], parent=parent, plan=TrainPlan(tool="new_tool", params={"name": config["name"]}),
       inputs={"train_rows": len(train.y)}, val_before={}, val_after={})
print(json.dumps({"steps_added": result.steps_added}))
'''


STDERR_TAIL_BYTES = 64 * 1024


def read_tail(path: Path, size: int = STDERR_TAIL_BYTES) -> bytes:
    """The last `size` bytes of a file (all of it when shorter; empty when missing)."""
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            handle.seek(max(0, end - size))
            return handle.read()
    except OSError:
        return b""


def error_summary(stderr: str, limit: int = 300) -> str:
    """The exception line of a child traceback, plus the tool's own line number when it shows."""
    lines = [l.strip() for l in (stderr or "").strip().splitlines() if l.strip()]
    if not lines:
        return "no error output"
    last = lines[-1]
    where = next((l for l in reversed(lines) if 'File "new_tool.py"' in l), None)
    text = last if where is None else f"{last} ({where.split(',', 1)[-1].strip()})"
    return text[:limit]


def run_tool(code: str, name: str, parent_dir: Path, train, work: Path, limits: ToolLimits | None = None,
             disabled=()) -> ToolOutcome:
    """Static check, then train in a child process limited in time and memory, then automatic checks.

    ``disabled`` (thresholds disabled_tools) reaches the child's ``api.train`` and the automatic output checks."""
    import time
    from rsi.core import load_model
    from .race import check_state
    limits = limits or ToolLimits()
    problems = static_check(code, limits)
    if problems:
        return ToolOutcome(False, "static", problems)
    folder = Path(tempfile.mkdtemp(prefix="newtool-", dir=work))
    (folder / "new_tool.py").write_text(code, encoding="utf-8")
    np.savez(folder / "train.npz", x=train.x, y=train.y, ids=np.asarray(train.ids, dtype=str),
             new=np.asarray(train.new, bool), group=np.asarray(train.group, np.int64))
    out = folder / "out"
    root = str(Path(__file__).resolve().parents[2])
    config = {"sys_path": [root], "memory_mb": limits.memory_mb, "parent_dir": str(parent_dir),
              "train_npz": str(folder / "train.npz"), "code": str(folder / "new_tool.py"), "out_dir": str(out),
              "name": name, "disabled_tools": [str(n) for n in disabled or ()]}
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET"))}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    started = time.perf_counter()
    # The result comes back through files (out_dir); stdout is discarded and stderr goes to a file of which only the
    # tail is read, so a tool that prints in a loop cannot fill the parent's memory.
    err_path = folder / "stderr.txt"
    try:
        with err_path.open("wb") as err:
            done = subprocess.run([sys.executable, "-I", "-c", CHILD, json.dumps(config)], cwd=folder, env=env,
                                  stdout=subprocess.DEVNULL, stderr=err, timeout=limits.timeout_s)
    except subprocess.TimeoutExpired:
        return ToolOutcome(False, "run", [f"time limit {limits.timeout_s:g}s exceeded"], time.perf_counter() - started)
    seconds = time.perf_counter() - started
    # Bytes, decoded with replacement: the child's traceback may carry paths in the console code page.
    stderr = read_tail(err_path).decode("utf-8", errors="replace")
    if done.returncode != 0:
        return ToolOutcome(False, "run", ["child failed: " + error_summary(stderr)], seconds, stderr=stderr[-2000:])
    try:
        parent = load_model(parent_dir)
        state = load_model(out)
    except Exception as exc:
        return ToolOutcome(False, "checks", [f"output not loadable: {exc}"[:300]], seconds)
    problems = check_state(state, parent) + structure_problems(state, parent, disabled)
    return ToolOutcome(not problems, "done" if not problems else "checks", problems, seconds, str(out))
