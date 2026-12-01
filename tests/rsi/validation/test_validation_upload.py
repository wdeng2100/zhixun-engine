"""SwanLab upload skeleton: payload shape, privacy scan, fake client. Nothing is uploaded."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import rsi_swanlab_upload as up  # noqa: E402


def test_payload_has_one_step_per_round_and_stage_end_hidden_metrics(plain_run):
    name, config, steps = up.build_payload(plain_run)
    assert len(steps) == 10 and config["primary_metric"] == "macro_f1"
    ends = [row for row, _ in steps if "hidden_new_metric" in row]
    assert [row["stage"] for row in ends] == [2, 3] and all("hidden_carry_in_metric" in row for row in ends)
    assert all("candidate_metric" in row for row, _ in steps)
    assert "run_dir" not in str(config)


def test_privacy_scan_rejects_paths_and_addresses():
    for text in ("C:\\Users\\someone\\x", "/home/someone/y", "someone@example.com", "\\\\server\\share"):
        with pytest.raises(ValueError):
            up.require_public({"k": text})
    assert up.require_public({"k": ["round 3 stage 2", 1.5]})


def test_publish_with_a_fake_swanlab(plain_run, tmp_path, monkeypatch):
    logged = []

    class Run:
        def log(self, data, step):
            logged.append((step, data))

    settings = type("Settings", (), {"Probe": staticmethod(lambda **k: k), "Terminal": staticmethod(lambda **k: k),
                                     "Core": staticmethod(lambda **k: k), "__new__": lambda cls, **k: k})
    fake = types.SimpleNamespace(Settings=settings, init=lambda **k: Run(), finish=lambda: None, Text=lambda t: t)
    monkeypatch.setitem(sys.modules, "swanlab", fake)
    name, count = up.publish(plain_run, None, mode="offline", project="proj", public=False, log_dir=tmp_path)
    assert count == 10 and len(logged) == 10 and logged[0][0] == 0
