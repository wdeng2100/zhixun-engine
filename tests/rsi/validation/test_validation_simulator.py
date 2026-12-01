"""Simulator: ten rounds by the SDK protocol with the minimal harness, parent chain, measurement, protocol faults."""
import json
from pathlib import Path

import numpy as np
import pytest

from rsi.validation import run
from rsi.validation.simulator import MockLLM, resolve_llm

HERE = Path(__file__).parent


def checkpoint_meta(path):
    with np.load(path, allow_pickle=False) as arrays:
        return json.loads(str(arrays["metadata"]))


def test_ten_rounds_complete_by_protocol(plain_run):
    assert plain_run["rounds"] == 10 and plain_run["rounds_failed"] == []
    assert [e["status"] for e in plain_run["entries"]] == ["ok"] * 10
    assert plain_run["round_stage"] == [1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    for entry in plain_run["entries"]:
        assert entry["model_calls"], "every round needs a real model call"
        assert entry["record"]["model_call_ids"] == [c["call_id"] for c in entry["model_calls"]]
        assert entry["history_reads"] == 1


def test_parent_chain_and_cumulative_steps(plain_run):
    """R2 and R15: each round continues the artifact the previous round selected, steps only grow."""
    store = Path(plain_run["run_dir"]) / "store"
    previous = None
    steps = []
    for entry in plain_run["entries"]:
        if previous is not None:
            assert entry["parent_artifact_id"] == previous
        candidate = entry["candidate_artifact_ids"][0]
        meta = checkpoint_meta(store / candidate / "checkpoint.npz")
        report = json.loads((store / candidate / "training.json").read_text(encoding="utf-8"))
        parent_meta = checkpoint_meta(store / entry["parent_artifact_id"] / "checkpoint.npz")
        assert report["initial_steps"] == parent_meta["steps"]          # continued from the parent that was mounted
        assert meta["steps"] > parent_meta["steps"]
        steps.append(meta["steps"])
        previous = entry["selected_artifact_id"]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)


def test_candidate_is_measured_on_cumulative_public_validation(plain_run, twin_stream):
    for entry in plain_run["entries"]:
        block = next(iter(entry["candidate_metrics"].values()))
        assert block["all"]["n"] == twin_stream["stages"][entry["stage"] - 1]["validation_rows"]
        if entry["stage"] > 1:
            assert block["new"]["n"] == twin_stream["stages"][entry["stage"] - 1]["new_validation"]
            assert block["old"]["n"] + block["new"]["n"] == block["all"]["n"]
        assert {"accuracy", "macro_f1"} <= set(block["all"])


def test_hidden_rows_measured_at_each_stage_end(plain_run):
    stages = plain_run["stages"]
    assert sorted(stages) == ["1", "2", "3"]
    assert stages["1"]["hidden_new"] is None
    for key in ("2", "3"):
        assert stages[key]["hidden_new"]["all"]["n"] > 0
        assert stages[key]["hidden_carry_in"]["all"]["n"] == stages[key]["hidden_new"]["all"]["n"]
    assert plain_run["terminal"]["final_hidden"]["all"]["n"] > 0
    assert plain_run["resources"]["cpu_hidden_s"] > 0 and plain_run["resources"]["cpu_train_s"] > 0


def test_resources_count_calls_and_tokens(plain_run):
    res = plain_run["resources"]
    assert res["model_calls"] == 10 and res["prompt_tokens"] > 0 and res["completion_tokens"] > 0


def test_mock_llm_script_and_length_cut():
    llm = MockLLM(["one", "x" * 400])
    assert llm([{"role": "user", "content": "hi"}], {})["choices"][0]["message"]["content"] == "one"
    cut = llm([{"role": "user", "content": "hi"}], {"max_tokens": 5})["choices"][0]
    assert cut["finish_reason"] == "length" and len(cut["message"]["content"]) <= 15
    assert resolve_llm(llm) is llm
    with pytest.raises(ValueError):
        resolve_llm("gpt")


@pytest.mark.parametrize("mode,failed", [("no_finish", True), ("unknown_selected", True), ("keep", False),
                                          ("restore_parent", False), ("state", False)])
def test_protocol_modes(twin_stream, tmp_path, mode, failed):
    result = run("probe_harness", twin_stream, "mock", rounds=2, run_dir=tmp_path / mode,
                 pythonpath=[HERE], env={"RSI_PROBE_MODE": mode})
    assert bool(result["rounds_failed"]) == failed
    if failed:
        # A failed round keeps the parent and the next round starts from the same artifact.
        assert {e["selected_artifact_id"] for e in result["entries"]} == {result["entries"][0]["parent_artifact_id"]}
    else:
        assert all(e["decision"] == "parent" for e in result["entries"])
    if mode == "state":
        assert result["entries"][0]["state_saved"] and result["entries"][1]["state_saved"]


def test_wall_clock_limit_fails_the_round(twin_stream, tmp_path):
    result = run("probe_harness", twin_stream, "mock", rounds=1, run_dir=tmp_path / "slow", pythonpath=[HERE],
                 env={"RSI_PROBE_MODE": "no_finish"}, round_timeout_s=0.5)
    assert result["rounds_failed"] == [1]


def test_secrets_do_not_reach_the_harness(twin_stream, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTRIO_API_KEY", "secret-value-123")
    result = run("probe_harness", twin_stream, "mock", rounds=1, run_dir=tmp_path / "env", pythonpath=[HERE],
                 env={"RSI_PROBE_MODE": "keep"})
    assert result["entries"][0]["record"]["reason"] == "key-absent"      # the variable was stripped from the child
    assert "secret-value-123" not in json.dumps(result)
