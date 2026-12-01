"""Stand-in for one train container in the executor tests (no docker): the official SDK and a tiny harness.

The fake runner passes the container's mounts as FAKE_MOUNTS (container path -> host path). This process reads
the start frame the host wrote for the container, records what a container would see (frame paths, mounted
files, state), maps the container paths to the host paths and runs one round through the SDK: history, one
model call, a byte copy of the parent as candidate, a state save, finish. Round 1 selects its candidate, later
rounds keep the parent. It ends with the cgroup line the real wrapper prints (FAKE_MEMORY bytes, FAKE_USEC).
FAKE_MODE=silent reads the frame and then waits without answering (wall-clock limit test).
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

from contest_harness.protocol import read_frame
from contest_harness.round import Round

mounts = json.loads(os.environ["FAKE_MOUNTS"])
frame = read_frame(sys.stdin)
if os.environ.get("FAKE_MODE") == "silent":
    time.sleep(60)
    raise SystemExit(0)
projection = frame["task_contract"]["public_projection"]
observed = {"train_path": projection["train_path"], "validation_path": projection["validation_path"],
            "state_path": frame["state_path"], "model_name": frame["model_name"], "targets": sorted(mounts),
            "previous_files": sorted(p.name for p in Path(mounts["/previous"]).iterdir()),
            "credential_names": sorted(k for k in os.environ if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET")))}
projection["train_path"] = mounts[projection["train_path"]]
projection["validation_path"] = mounts[projection["validation_path"]]
if frame["state_path"]:
    frame["state_path"] = mounts[frame["state_path"]]
rnd = Round(frame, sys.stdin, sys.stdout)
rnd.parent.root = Path(mounts["/previous"])
work = Path(mounts["/workspace"])
history = rnd.history()
receipt = rnd.model([{"role": "user", "content": "fake container round %d" % rnd.round_index}], max_tokens=16)
observed["state_note"] = (Path(rnd.state_path) / "note.txt").read_text(encoding="utf-8") if rnd.state_path else None
observed["train_rows"] = sum(1 for _ in rnd.data.training_rows())
candidate = work / "candidate"
candidate.mkdir()
paths = list(rnd.parent.descriptor["checkpoint_paths"])
for name in paths:
    shutil.copyfile(rnd.parent.path(name), candidate / name)
submitted = rnd.submit_candidate(candidate, hypothesis="Copy the parent.", change_summary="Byte copy of the parent.",
                                 configuration={"round": rnd.round_index}, seed=0, checkpoint_paths=paths,
                                 code_paths=[], predict_argv=["python3", "/app/harness.py", "predict"])
state = rnd.state_workspace(work / "state")
(state / "note.txt").write_text("round %d" % rnd.round_index, encoding="utf-8")
rnd.save_state(state)
(work / "observed.json").write_text(json.dumps(observed), encoding="utf-8")
selected = submitted["artifact_id"] if rnd.round_index == 1 else rnd.parent.artifact_id
rnd.finish(selected_artifact_id=selected, hypothesis="Copy the parent.", change_summary="Byte copy of the parent.",
           reason="Fake container round %d." % rnd.round_index,
           configuration={"rsi": 1, "kind": "experiment", "notes_cited": ["n1"]}, seed=0,
           history_ids=[item["id"] for item in history], model_call_ids=[receipt.call_id])
print("RSI_SIM_CGROUP %s %s" % (os.environ["FAKE_MEMORY"], os.environ["FAKE_USEC"]), file=sys.stderr)
