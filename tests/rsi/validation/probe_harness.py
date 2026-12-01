"""Probe harness for simulator protocol tests; behaviour chosen by RSI_PROBE_MODE."""
import os
from pathlib import Path

from rsi.validation.dummy_harness import predict  # noqa: F401


def train(rnd):
    mode = os.environ.get("RSI_PROBE_MODE", "keep")
    history = rnd.history()
    receipt = rnd.model([{"role": "user", "content": "probe"}], max_tokens=16)
    if mode == "no_finish":
        return
    if mode == "unknown_selected":
        selected = "no-such-artifact"
    elif mode == "restore_parent":
        target = Path(os.environ["CONTEST_WORK"]) / "restored"
        rnd.restore_artifact(rnd.parent.artifact_id, target)
        assert (target / "checkpoint.npz").read_bytes() == rnd.parent.path("checkpoint.npz").read_bytes()
        selected = rnd.parent.artifact_id
    elif mode == "state":
        state = rnd.state_workspace(Path(os.environ["CONTEST_WORK"]) / "state")
        (state / "note.txt").write_text("round %d" % rnd.round_index, encoding="utf-8")
        rnd.save_state(state)
        selected = rnd.parent.artifact_id
    else:
        selected = rnd.parent.artifact_id
    reason = "key-present" if os.environ.get("PYTRIO_API_KEY") else "key-absent"
    rnd.finish(selected_artifact_id=selected, hypothesis="probe", change_summary="probe", reason=reason,
               configuration={"mode": mode}, seed=0, history_ids=[h["id"] for h in history],
               model_call_ids=[receipt.call_id])
