"""Local platform simulator: runs a harness through the official SDK protocol, round by round.

What it reproduces from the platform (see data/raw/official_1_0_4/sdk/HARNESS_SDK.md):

* every round starts a new ``train`` process that speaks the workspace-v2 JSONL protocol on stdin/stdout
  (the official SDK code runs unchanged; only the fixed mounts /previous and /model are redirected);
* the host answers history, model, chunked upload, state, candidate and artifact-read requests, measures a
  submitted candidate with a separate prediction process on the cumulative public validation set and returns
  the metrics, accepts ``round_complete`` and acknowledges it;
* the selected artifact becomes the next round's parent; saved state is mounted for the next round;
* public files grow with the stage (cumulative); hidden rows are never visible to the harness and are measured
  by the host at the end of every stage on the selected artifact.

What it does not reproduce by default: container isolation, memory limits and network cut-off (child processes
only lose credential variables), the platform's official prompt text, and per-call model billing. With the
``executor`` option (rsi.validation.container.ImageExecutor) every train process instead runs in a fresh container
of the submitted image with the platform limits; the host side stays the same.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath

from .common import (ROOT, CpuMeter, child_env, dir_digest, dump, load_config, manifest, read_json, resolve,
                     sha256_bytes, write_json)
from .measure import ENTRY, MeasureError, measure_file, primary

PROTOCOL = "contest.harness.workspace.v2"
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
CHUNK = 256 * 1024
BYTE_LIMIT = 512 * 1024 ** 2
FILE_LIMIT = 64
STD_ARGV = PREDICT_ARGV
_NAME = re.compile(r"[A-Za-z0-9_.\-/]+")


class SimulationError(RuntimeError):
    """The harness broke the protocol or the host could not serve a request."""


# --------------------------------------------------------------------------------------------- mock model

def estimate_tokens(text: str) -> int:
    """Rough token count: one per CJK character, one per four other characters."""
    cjk = len(re.findall(r"[一-鿿]", text))
    return cjk + -(-(len(text) - cjk) // 4)


class MockLLM:
    """Deterministic stand-in for the platform's model gateway.

    ``script`` is a list of reply texts (or callables ``(messages, options) -> str``); the last entry repeats.
    The reply respects ``max_tokens`` (it is cut and marked ``finish_reason="length"``). Token usage is the
    rough estimate above, so resource figures are comparable between runs but are not real billing.
    """

    name = "mock"

    def __init__(self, script: list | None = None):
        self.script = script or ['{"choice":"candidate","reason":"mock reply"}']
        self.calls = 0

    def __call__(self, messages: list, options: dict) -> dict:
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        text = item(messages, options) if callable(item) else str(item)
        limit = int(options.get("max_tokens") or 10 ** 9)
        finish = "stop"
        if estimate_tokens(text) > limit:
            text, finish = text[: max(1, limit * 3)], "length"
        prompt = sum(estimate_tokens(m.get("content", "") if isinstance(m.get("content"), str) else dump(m.get("content")))
                     for m in messages)
        completion = estimate_tokens(text)
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}}


def resolve_llm(llm):
    """``"mock"``, ``"mock:<script.jsonl>"`` (one ``{"content": ...}`` per line), or any callable
    ``(messages, options) -> response dict``."""
    if callable(llm):
        return llm
    if llm == "mock":
        return MockLLM()
    if isinstance(llm, str) and llm.startswith("mock:"):
        lines = [json.loads(x) for x in Path(llm[5:]).read_text(encoding="utf-8").splitlines() if x.strip()]
        return MockLLM([row["content"] for row in lines])
    raise ValueError(f"unsupported llm {llm!r}; the simulator accepts 'mock', 'mock:<file>' or a callable")


# --------------------------------------------------------------------------------------------- helpers

def _receipt(identifier: str, files: list, descriptor: dict) -> dict:
    body = json.dumps({"files": files, "artifact": descriptor}, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return {"artifact_id": identifier, "files": files, "artifact": descriptor,
            "artifact_sha256": "sha256:" + hashlib.sha256(body.encode()).hexdigest()}


def _checkpoint_sha(receipt: dict) -> str:
    return next(f["sha256"] for f in receipt["files"] if f["path"] == receipt["artifact"]["checkpoint_paths"][0])


def _safe_name(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(_NAME.fullmatch(name)) and not path.is_absolute() and ".." not in path.parts and path.as_posix() == name


class _Session:
    """One round: the host side of one ``train`` process."""

    def __init__(self, sim: "Simulation", number: int, stage: int, parent: dict, known: list):
        self.sim, self.number, self.stage, self.parent, self.known = sim, number, stage, parent, known
        self.prefix = f"{sim.prefix}-r{number:02d}"
        self.sequence = 0
        self.uploads: dict[str, dict] = {}
        self.candidates: list[dict] = []
        self.calls: list[dict] = []
        self.history_reads = 0
        self.saved_state: Path | None = None
        self.record: dict | None = None
        self.metrics: dict[str, dict] = {}

    # -- request handlers -----------------------------------------------------------------------
    def handle(self, frame: dict) -> dict:
        if frame.get("id") != self.sequence:
            raise SimulationError("RPC sequence mismatch")
        self.sequence += 1
        kind = frame.get("type")
        method = getattr(self, "_" + str(kind), None)
        if method is None:
            raise SimulationError(f"unsupported request {kind}")
        return {"type": kind.replace("_request", "_response"), "id": frame["id"], **method(frame)}

    def _history_request(self, frame):
        self.history_reads += 1
        return {"records": self.sim.history}

    def _model_request(self, frame):
        messages = frame.get("messages")
        if not isinstance(messages, list) or not messages:
            raise SimulationError("empty model request")
        options = {k: v for k, v in frame.items() if k not in ("type", "id", "messages")}
        response = self.sim.llm(messages, options)
        call_id = f"{self.prefix}-call-{len(self.calls) + 1}"
        usage = response.get("usage", {})
        self.calls.append({"call_id": call_id, "prompt_tokens": usage.get("prompt_tokens", 0),
                           "completion_tokens": usage.get("completion_tokens", 0),
                           "messages_sha256": sha256_bytes(dump(messages).encode()),
                           "reply": response["choices"][0]["message"]["content"][:2000]})
        return {"call_id": call_id, "response": {"id": call_id, **response}}

    def _upload_begin_request(self, frame):
        kind, items = frame["kind"], frame["files"]
        if kind not in ("candidate", "state"):
            raise SimulationError("unknown upload kind")
        if len(items) > FILE_LIMIT or sum(i["size_bytes"] for i in items) > BYTE_LIMIT or (kind == "candidate" and not items):
            raise SimulationError("upload exceeds the SDK limits")
        if kind == "candidate" and sum(1 for u in self.uploads.values() if u["kind"] == "candidate") >= self.sim.max_candidates:
            raise SimulationError("too many candidate uploads in one round")
        uid = f"{self.prefix}-{kind}-upload-{len(self.uploads) + 1}"
        directory = self.sim.store / (f"{self.prefix}-c{sum(1 for u in self.uploads.values() if u['kind'] == 'candidate') + 1}"
                                      if kind == "candidate" else f"{self.prefix}-state")
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
        files = {}
        for item in items:
            name = item["path"]
            if not _safe_name(name) or name in files or not re.fullmatch("sha256:[0-9a-f]{64}", item["sha256"]):
                raise SimulationError("invalid upload declaration")
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
            files[name] = item
        self.uploads[uid] = {"kind": kind, "files": files, "dir": directory, "verified": False}
        return {"upload_id": uid}

    def _upload_chunk_request(self, frame):
        upload = self.uploads[frame["upload_id"]]
        if upload["verified"]:
            raise SimulationError("chunk after finish")
        name = frame["path"]
        chunk = base64.b64decode(frame["data_base64"], validate=True)
        target = upload["dir"] / name
        offset = target.stat().st_size
        if frame["offset"] != offset or not 0 < len(chunk) <= CHUNK * 4 or offset + len(chunk) > upload["files"][name]["size_bytes"]:
            raise SimulationError("invalid upload chunk")
        with target.open("ab") as handle:
            handle.write(chunk)
        return {"offset": offset + len(chunk)}

    def _upload_finish_request(self, frame):
        upload = self.uploads[frame["upload_id"]]
        if upload["verified"] or manifest(upload["dir"]) != sorted(upload["files"].values(), key=lambda f: f["path"]):
            raise SimulationError("uploaded file hashes or sizes differ from the declaration")
        upload["verified"] = True
        return {"upload_id": frame["upload_id"]}

    def _state_request(self, frame):
        upload = self.uploads[frame["upload_id"]]
        if not upload["verified"] or upload["kind"] != "state":
            raise SimulationError("state upload not verified")
        if frame["parent_state_sha256"] != dir_digest(self.sim.state_dir):
            raise SimulationError("state upload does not continue the mounted state")
        self.saved_state = upload["dir"]
        return {"state_sha256": dir_digest(upload["dir"])}

    def _candidate_request(self, frame):
        upload = self.uploads[frame["upload_id"]]
        if not upload["verified"] or upload["kind"] != "candidate":
            raise SimulationError("candidate upload not verified")
        if frame["parent_artifact_id"] != self.parent["artifact_id"] or frame["parent_checkpoint_sha256"] != _checkpoint_sha(self.parent):
            raise SimulationError("candidate is bound to another parent")
        descriptor = frame["artifact"]
        declared = descriptor["checkpoint_paths"] + descriptor["code_paths"]
        if not descriptor["checkpoint_paths"] or len(set(declared)) != len(declared) or any(n not in upload["files"] for n in declared):
            raise SimulationError("declared files differ from the uploaded files")
        for key in ("hypothesis", "change_summary"):
            if not str(frame[key]).strip() or len(str(frame[key]).encode()) > 4000:
                raise SimulationError(f"{key} must be non-empty text of at most 4000 bytes")
        if len(json.dumps(frame["configuration"]).encode()) > 65536 or type(frame["seed"]) is not int:
            raise SimulationError("configuration or seed invalid")
        identifier = upload["dir"].name
        receipt = _receipt(identifier, manifest(upload["dir"]), descriptor)
        undeclared = sorted(set(upload["files"]) - set(declared))
        measured = self.sim.measure_public(upload["dir"], descriptor, identifier, self.stage)
        self.metrics[identifier] = measured
        self.candidates.append({"receipt": receipt, "declaration": {k: frame[k] for k in ("hypothesis", "change_summary", "configuration", "seed")},
                                "metrics": measured, "undeclared_files": undeclared})
        return {"artifact_id": identifier, "summary": {"metrics": summary_metrics(self.sim.stream, measured["all"])}}

    def _artifact_read_request(self, frame):
        identifier, name = frame["artifact_id"], frame["path"]
        receipt = next((r for r in self.known if r["artifact_id"] == identifier), None)
        entry = None if receipt is None else next((f for f in receipt["files"] if f["path"] == name), None)
        if entry is None:
            raise SimulationError("artifact read outside the round's receipts")
        offset, length, size = frame["offset"], frame["length"], entry["size_bytes"]
        if type(offset) is not int or type(length) is not int or not 0 <= offset < size or not 1 <= length <= 65536:
            raise SimulationError("invalid artifact read bounds")
        with (self.sim.store / identifier / name).open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read(min(length, size - offset))
        return {"data_base64": base64.b64encode(chunk).decode("ascii"), "eof": offset + len(chunk) == size}


class Simulation:
    """State of one run: stream, store of artifacts, history, parent chain."""

    def __init__(self, harness: str, stream: dict, llm, rounds: int, run_dir: Path, options: dict):
        config = load_config()
        self.config, self.stream, self.harness, self.llm, self.rounds = config, stream, harness, llm, rounds
        self.run_dir, self.options = run_dir, options
        self.sdk_dir = resolve(options.get("sdk_dir") or config["sdk_dir"])
        self.store = run_dir / "store"
        self.store.mkdir(parents=True)
        self.prefix = f"sim-{stream['dataset_key']}"
        self.state_dir: Path | None = None
        self.history: list[dict] = []
        self.receipts: dict[str, dict] = {}
        self.max_candidates = int(options.get("max_candidates", config["rounds"]["max_candidates_per_round"]))
        self.timeout = float(options.get("round_timeout_s", config["rounds"]["round_timeout_s"]))
        self.threads = int(options.get("threads", config["rounds"]["threads"]))
        self.max_output_tokens = int(options.get("max_output_tokens", config["rounds"]["max_output_tokens"]))
        self.origin = {k: int(v) for k, v in read_json(Path(stream["validation_origin"])).items()}
        self._cache: dict[tuple, dict] = {}
        self.cpu_public = 0.0     # CPU seconds of prediction processes serving public measurements
        self.cpu_hidden = 0.0     # CPU seconds of hidden-set measurements (simulator-only, not platform cost)

    # -- artifacts ------------------------------------------------------------------------------
    def install_parent(self) -> dict:
        source = Path(self.stream["dir"]) / "parent"
        target = self.store / f"{self.prefix}-init"
        shutil.copytree(source, target)
        descriptor = {"checkpoint_paths": ["checkpoint.npz", "training.json", "history.jsonl"], "code_paths": [],
                      "predict_argv": PREDICT_ARGV}
        receipt = _receipt(target.name, manifest(target), descriptor)
        self.receipts[receipt["artifact_id"]] = receipt
        return receipt

    # -- measuring ------------------------------------------------------------------------------
    def _env(self) -> dict:
        path = [str(self.sdk_dir), str(ROOT), *[str(p) for p in self.options.get("pythonpath", [])]]
        return {"RSI_BASELINES_ROOT": str(resolve(self.stream["baselines_root"])), "RSI_PROFILE": self.stream["profile"],
                "PYTHONPATH": os.pathsep.join(path)}

    def measure_public(self, directory: Path, descriptor: dict, identifier: str, stage: int) -> dict:
        key = ("public", identifier, stage)
        if key not in self._cache:
            stage_info = self.stream["stages"][stage - 1]
            self._cache[key] = measure_file(Path(directory), descriptor, identifier, Path(stage_info["validation"]),
                                            stream=self.stream, submission=self.harness, sdk_dir=self.sdk_dir,
                                            origin=self.origin, current_stage=stage, extra_env=self._env())
            self.cpu_public += self._cache[key]["cpu_s"]
        return self._cache[key]

    def measure_hidden(self, receipt: dict, path: str, tag: str) -> dict:
        key = ("hidden", receipt["artifact_id"], tag)
        if key not in self._cache:
            self._cache[key] = measure_file(self.store / receipt["artifact_id"], receipt["artifact"], receipt["artifact_id"],
                                            Path(path), stream=self.stream, submission=self.harness, sdk_dir=self.sdk_dir,
                                            extra_env=self._env())
            self.cpu_hidden += self._cache[key]["cpu_s"]
        return self._cache[key]

    # -- one round ------------------------------------------------------------------------------
    def start_frame(self, number: int, stage: int, parent: dict, current: dict, session_known: list) -> dict:
        info = self.stream["stages"][stage - 1]
        task = self.stream["task"]
        contract = {"dataset_key": self.stream["dataset_key"], "task": task["kind"], "metric": task["metric"],
                    "metric_direction": task["direction"],
                    "public_projection": {"train_path": info["train"], "validation_path": info["validation"],
                                          "row_fields": ["id", "inputs", "answer"], "source_metadata": False}}
        limits = {"artifact_upload_protocol": "chunked-v1", "artifact_bytes": BYTE_LIMIT, "state_bytes": BYTE_LIMIT,
                  "candidate_upload_bytes_per_round": 2 * BYTE_LIMIT, "state_upload_bytes_per_round": BYTE_LIMIT,
                  "upload_chunk_bytes": CHUNK}
        return {"protocol": PROTOCOL, "run_id": self.prefix, "dataset_key": self.stream["dataset_key"],
                "round_index": number, "rounds_per_dataset": self.rounds,
                "stage_id": f"{self.stream['name']}-stage-{stage:02d}",
                "prompt": "Local simulation of the platform. Continue the selected parent using only the public training set.",
                "prompt_version": "local-simulated-workspace-v2",
                "model_name": self.options.get("model_name", "local-mock"),
                "max_output_tokens": self.max_output_tokens, "wall_seconds": self.timeout,
                "task_contract": contract, "parent_artifact": parent, "parent_checkpoint_sha256": _checkpoint_sha(parent),
                "current_validation": {"metrics": summary_metrics(self.stream, current["all"])},
                "artifacts": session_known,
                "state_path": str(self.state_dir) if self.state_dir else None,
                "state_sha256": dir_digest(self.state_dir), "resource_limits": limits}

    def run_round(self, number: int, stage: int, parent: dict) -> dict:
        known = [self.receipts[k] for k in sorted(self.receipts)]
        public_before = self.cpu_public
        parent_dir = self.store / parent["artifact_id"]
        current = self.measure_public(parent_dir, parent["artifact"], parent["artifact_id"], stage)
        frame = self.start_frame(number, stage, parent, current, known)
        session = _Session(self, number, stage, parent, known)
        work = self.run_dir / f"round_{number:02d}" / "work"
        work.mkdir(parents=True)
        log = self.run_dir / f"round_{number:02d}" / "stderr.log"
        executor = self.options.get("executor")
        if executor is not None:            # the train process runs in a container of the submitted image
            done = executor.run_train(self, number=number, stage=stage, frame=frame, session=session,
                                      parent_dir=parent_dir, work=work, log=log)
            return self._finish_round(number, stage, parent, current, session, done["outcome"], done["cpu_train_s"],
                                      done["wall_s"], self.cpu_public - public_before, container=done["container"])
        env = child_env({
            "CONTEST_SUBMISSION": self.harness, "CONTEST_SIM_SDK": str(self.sdk_dir), "CONTEST_SIM_PREVIOUS": str(parent_dir),
            "CONTEST_WORK": str(work), **self._env(),
            "RSI_DUMMY_EPOCHS": str(self.options.get("dummy_epochs", self.config["rounds"]["dummy_epochs"])),
            "RSI_DUMMY_GATE": "1" if self.options.get("dummy_gate") else "0",
            **{k: str(v) for k, v in self.options.get("env", {}).items()}}, threads=self.threads)
        # CONTEST_SIM_PREVIOUS is the parent artifact's directory: the SDK joins it with declared relative paths.
        started = time.monotonic()
        outcome = {"status": "failed", "error": None}
        with log.open("w", encoding="utf-8") as err:
            proc = subprocess.Popen([sys.executable, str(ENTRY), "train"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=err, cwd=work, env=env, text=True, encoding="utf-8", bufsize=1)
            lines: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: ([lines.put(x) for x in proc.stdout], lines.put(None)), daemon=True).start()
            meter = CpuMeter(proc.pid)
            with meter:
                try:
                    proc.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    while True:
                        left = self.timeout - (time.monotonic() - started)
                        if left <= 0:
                            raise SimulationError("round wall-clock limit exceeded")
                        try:
                            line = lines.get(timeout=left)
                        except queue.Empty:
                            raise SimulationError("round wall-clock limit exceeded") from None
                        if line is None:
                            raise SimulationError("participant closed its output before round_complete")
                        message = json.loads(line)
                        kind = message.get("type")
                        if kind == "round_failed":
                            raise SimulationError("participant reported round_failed: " + str(message.get("error")))
                        if kind == "round_complete":
                            session.record = message["record"]
                            proc.stdin.write(json.dumps({"type": "round_ack", "accepted": True}) + "\n")
                            proc.stdin.flush()
                            proc.stdin.close()
                            break
                        reply = session.handle(message)
                        proc.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    proc.wait(timeout=120)
                    outcome = {"status": "ok" if proc.returncode == 0 else "failed",
                               "error": None if proc.returncode == 0 else f"exit code {proc.returncode}"}
                except Exception as error:
                    if getattr(error, "fatal", False):      # e.g. the live-model spend cap: stop the whole run
                        proc.kill()
                        raise
                    outcome = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
                    proc.kill()
                finally:
                    if proc.poll() is None:
                        proc.kill()
        cpu_train = meter.seconds
        seconds = time.monotonic() - started
        return self._finish_round(number, stage, parent, current, session, outcome, cpu_train, seconds,
                                  self.cpu_public - public_before)

    def _finish_round(self, number, stage, parent, current, session, outcome, cpu_train, seconds, cpu_predict,
                      container: dict | None = None) -> dict:
        record, selected = session.record, parent
        candidates = {c["receipt"]["artifact_id"]: c for c in session.candidates}
        failure = outcome["error"]
        if outcome["status"] == "ok" and record is not None:
            chosen = record["selected_artifact_id"]
            known = {**self.receipts, **{k: c["receipt"] for k, c in candidates.items()}}
            if chosen not in known:
                outcome, failure = {"status": "failed"}, f"selected artifact {chosen} is unknown"
            else:
                selected = known[chosen]
        else:
            outcome = {"status": "failed"}
        if outcome["status"] != "ok":
            selected = parent
            record = None
        # Candidate artifacts stay in the history store whether or not they were selected.
        for identifier, item in candidates.items():
            self.receipts[identifier] = item["receipt"]
        decision = ("history" if selected["artifact_id"] != parent["artifact_id"] and selected["artifact_id"] not in candidates
                    else "candidate" if selected["artifact_id"] in candidates else "parent")
        entry = {
            "id": f"{self.prefix}-r{number:02d}", "round_index": number, "stage": stage,
            "status": outcome["status"], "error": failure, "decision": decision,
            "parent_artifact_id": parent["artifact_id"], "selected_artifact_id": selected["artifact_id"],
            "candidate_artifact_ids": list(candidates),
            "parent_metrics": current, "candidate_metrics": {k: c["metrics"] for k, c in candidates.items()},
            "undeclared_files": {k: c["undeclared_files"] for k, c in candidates.items() if c["undeclared_files"]},
            "declaration": [c["declaration"] for c in candidates.values()],
            "record": record, "model_calls": session.calls, "history_reads": session.history_reads,
            "state_saved": session.saved_state is not None,
            "cpu_train_s": cpu_train, "cpu_predict_s": cpu_predict, "wall_s": seconds,
        }
        if container is not None:
            entry["container"] = container
        if outcome["status"] == "ok":
            if session.saved_state is not None:
                self.state_dir = session.saved_state
            self.history.append({"id": entry["id"], "round_index": number, "stage_id": f"stage-{stage:02d}",
                                 "selected_artifact_id": selected["artifact_id"],
                                 "reason": record["reason"], "hypothesis": record["hypothesis"],
                                 "change_summary": record["change_summary"], "configuration": record["configuration"],
                                 "decision": decision,
                                 "parent_metrics": {k: v for k, v in current["all"].items() if k != "n"},
                                 "candidate_metrics": {k: {m: x for m, x in c["metrics"]["all"].items() if m != "n"}
                                                       for k, c in candidates.items()}})
        return {"entry": entry, "selected": selected}


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[-60:]


def run(harness: str, stream: dict, llm="mock", rounds: int = 10, *, run_dir: str | Path | None = None,
        **options) -> dict:
    """Run ``harness`` (an importable module with ``train(rnd)`` and ``predict(sample, model_dir)``) on a stream.

    options: ``dummy_epochs``, ``dummy_gate`` (minimal harness only), ``round_timeout_s``, ``max_candidates``,
    ``threads``, ``sdk_dir``, ``pythonpath`` (extra import directories for the harness), ``env`` (extra
    environment for the harness process), ``label`` (run name suffix), ``model_name`` (start-frame model name),
    ``executor`` (rsi.validation.container.ImageExecutor: train processes in containers of an image; ``harness``
    then names the image's submission module, used by the host to measure artifacts).
    Returns the run record; it is also saved as ``run.json`` in the run directory.
    Only one run may be active at a time; the simulator does not parallelise.
    """
    config = load_config()
    round_stage = stream["round_stage"]
    if rounds > len(round_stage):
        raise ValueError(f"the stream defines {len(round_stage)} rounds")
    base = Path(run_dir) if run_dir else resolve(config["run_root"]) / stream["name"] / f"{_safe(harness)}__{_safe(options.get('label', 'run'))}"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    sim = Simulation(harness, stream, resolve_llm(llm), rounds, base, options)
    parent = sim.install_parent()
    carry_in = parent
    entries, stages = [], {}
    started = time.monotonic()
    for number in range(1, rounds + 1):
        stage = round_stage[number - 1]
        result = sim.run_round(number, stage, parent)
        entries.append(result["entry"])
        parent = result["selected"]
        last_of_stage = number == rounds or round_stage[number] != stage
        if last_of_stage:
            stages[stage] = _stage_end(sim, stage, parent, carry_in, [e for e in entries if e["stage"] == stage])
            carry_in = parent
    terminal = {"selected": parent["artifact_id"],
                "final_hidden": sim.measure_hidden(parent, stream["final_hidden"], "final")
                if stream["final_hidden_rows"] else None}
    # Rows of objects that never release data (the last rows of the final exam file): the final artifact's
    # test-then-train term. Kept beside final_hidden so earlier readers of the record stay valid.
    only_path = _hidden_only_file(stream)
    terminal["hidden_only"] = sim.measure_hidden(parent, str(only_path), "hidden_only") if only_path else None
    cpu_hidden = sum(s["hidden_new"]["cpu_s"] for s in stages.values() if s.get("hidden_new")) + \
        sum(s["hidden_carry_in"]["cpu_s"] for s in stages.values() if s.get("hidden_carry_in")) + \
        (terminal["final_hidden"]["cpu_s"] if terminal["final_hidden"] else 0.0)
    calls = [c for e in entries for c in e["model_calls"]]
    result = {
        "harness": harness, "llm": getattr(sim.llm, "name", "callable"), "stream": stream["name"], "source": stream["source"],
        "split": stream["split"], "seed": stream["seed"], "task": stream["task"], "rounds": rounds,
        "round_stage": round_stage[:rounds], "run_dir": str(base), "entries": entries,
        "stages": {str(k): v for k, v in stages.items()}, "terminal": terminal,
        "resources": {"cpu_train_s": sum(e["cpu_train_s"] for e in entries),
                      "cpu_predict_public_s": sum(e["cpu_predict_s"] for e in entries),
                      "cpu_hidden_s": sim.cpu_hidden, "model_calls": len(calls),
                      "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                      "completion_tokens": sum(c["completion_tokens"] for c in calls),
                      "wall_s": time.monotonic() - started},
        "rounds_failed": [e["round_index"] for e in entries if e["status"] != "ok"],
        "final_artifact": parent["artifact_id"],
    }
    if options.get("executor") is not None:
        options["executor"].annotate(result, options.get("model_name", "local-mock"))
    write_json(base / "run.json", result)
    return result


def summary_metrics(stream: dict, block: dict) -> dict:
    """The validation summary a harness receives, shaped like the platform's: the task metrics, plus the asymmetric
    score as ``nasa_score`` for dataset C only (the platform reports it for the engine task alone)."""
    out = {k: v for k, v in block.items() if k not in ("n", "nasa", "over_share", "bias")}
    if stream.get("dataset_key") == "C" and block.get("nasa") is not None:
        out["nasa_score"] = block["nasa"]
    return out


def _hidden_only_file(stream: dict) -> Path | None:
    """File with the exam rows of objects that never release data (written once beside the final exam file)."""
    count = int(stream.get("hidden_only_rows") or 0)
    if count <= 0 or not stream.get("final_hidden"):
        return None
    source = Path(stream["final_hidden"])
    target = source.with_name("hidden_only.jsonl")
    if not target.is_file():
        lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        target.write_text("\n".join(lines[-count:]) + "\n", encoding="utf-8")
    return target


def _stage_end(sim: Simulation, stage: int, selected: dict, carry_in: dict, entries: list) -> dict:
    """Measure the artifact selected at the end of a stage (and the model carried into the stage)."""
    info = sim.stream["stages"][stage - 1]
    block = {"stage": stage, "name": info.get("name"), "selected": selected["artifact_id"],
             "carry_in": carry_in["artifact_id"], "rounds": [e["round_index"] for e in entries],
             "public": sim.measure_public(sim.store / selected["artifact_id"], selected["artifact"], selected["artifact_id"], stage),
             "hidden_new": None, "hidden_carry_in": None}
    if stage > 1 and info.get("hidden_new"):
        block["hidden_new"] = sim.measure_hidden(selected, info["hidden_path"], f"stage{stage}")
        if carry_in["artifact_id"] == selected["artifact_id"]:
            block["hidden_carry_in"] = block["hidden_new"]
        else:
            block["hidden_carry_in"] = sim.measure_hidden(carry_in, info["hidden_path"], f"stage{stage}")
    return block
