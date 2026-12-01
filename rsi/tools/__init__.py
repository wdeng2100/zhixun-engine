"""rsi.tools: general toolbox (see docs/rsi_接口约定.md section 5)."""
from __future__ import annotations

from .base import BaseTool as Tool
from .base import ToolContext
from .library import ALL_TOOLS

__all__ = ["Tool", "ToolContext", "registry", "describe"]


EXTRA_MODULES = ("extra_a", "extra_c")   # optional tool modules; each exposes TOOLS = [tool classes]


def tool_classes() -> list:
    """The library tools plus the tools of every optional module that is present."""
    import importlib
    classes = list(ALL_TOOLS)
    for name in EXTRA_MODULES:
        try:
            module = importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{name}":
                raise
            continue
        classes.extend(getattr(module, "TOOLS", []))
    return classes


def registry() -> dict[str, Tool]:
    """All toolbox tools by name (fresh instances)."""
    return {t.name: t for t in (cls() for cls in tool_classes())}


def _fmt_range(spec: dict) -> str:
    r = spec["range"]
    if spec["type"] in ("int", "float", "list_float"):
        return f"{r[0]:g}-{r[1]:g}"
    if spec["type"] == "bool":
        return "bool"
    return "|".join(str(v) for v in r)


def _fmt_default(spec: dict) -> str:
    d = spec["default"]
    if isinstance(d, list):
        return "[" + ",".join(f"{v:g}" for v in d) + "]"
    if isinstance(d, float):
        return f"{d:g}"
    return str(d)


def _line(tool, level: int) -> str:
    if level >= 3:
        return f"{tool.name}: {tool.summary[:50]}"
    if level == 2:
        return f"{tool.name}: {tool.summary}"
    params = ", ".join(f"{k}[{_fmt_range(v)}]={_fmt_default(v)}" for k, v in tool.params.items())
    s = f"{tool.name}: {tool.summary} | params: {params}"
    if level == 0:
        s += f" | when: {','.join(tool.symptoms) or 'any'} | risk: {tool.risks}"
    elif level == 1:
        s += f" | when: {','.join(tool.symptoms) or 'any'}"
    return s


def describe(tools: list[Tool], max_chars: int = 1200) -> str:
    """Compact tool list for the LLM prompt, never longer than max_chars.

    Detail is reduced level by level (risks, then params, then summaries) until it fits.
    """
    tools = list(tools)
    text = ""
    for level in range(4):
        text = "\n".join(_line(t, level) for t in tools)
        if len(text) <= max_chars:
            return text
    return text[:max_chars]
