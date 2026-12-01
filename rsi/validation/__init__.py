"""Local platform simulator and validation framework (route 4 of the rsi package)."""
from .replay import replay_decisions
from .scoring import score
from .simulator import run
from .streams import build_stream

__all__ = ["build_stream", "run", "score", "replay_decisions"]
