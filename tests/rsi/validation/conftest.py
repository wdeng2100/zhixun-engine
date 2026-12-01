"""Shared fixtures. Simulation tests run one process at a time (module-scoped, sequential)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from rsi.validation import build_stream, run  # noqa: E402


@pytest.fixture(scope="session")
def twin_stream(tmp_path_factory):
    """The twin-gas stream with its parent trained by the official baseline code (small and fast)."""
    return build_stream("twin_gas", "default", root=tmp_path_factory.mktemp("streams"))


@pytest.fixture(scope="session")
def plain_run(twin_stream, tmp_path_factory):
    """Ten rounds of the minimal harness through the simulator."""
    return run("rsi.validation.dummy_harness", twin_stream, "mock", rounds=10, run_dir=tmp_path_factory.mktemp("run") / "plain")
