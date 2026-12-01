"""Build and smoke-test the rsi harness image (docker/Dockerfile.rsi).

python scripts/build_rsi_image.py build            # fetch/verify wheels, assemble the allowlisted context, build
python scripts/build_rsi_image.py smoke            # describe + line-by-line predict with the official A, B, C parents
python scripts/build_rsi_image.py drill --dataset C   # two consecutive SDK train rounds in fresh containers (mock model)
python scripts/build_rsi_image.py newtool --dataset A # isolated run of a mock-model tool and of a memory hog
python scripts/build_rsi_image.py save --out D:/.../harness-rsi1.tar
python scripts/build_rsi_image.py all --out ...    # build, smoke, drill A/B/C, save

Every container runs with --cpus=2 --memory=4g --network=none (the platform sandbox). The drill host speaks the
workspace-v2 protocol itself (history, model, chunked upload, state, candidate, artifact read); the model is the
rule-based stand-in rsi.strategy.llm.mock_reply and candidates are measured on the host with rsi.core. In the
drill the selected artifact and the saved state of one round are mounted as parent and state of the next.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAG = "zhixun:rsi-4"
OFFICIAL = ROOT / "data/raw/official_1_0_4"
SDK_NAME = "contest-harness-sdk-1.0.4"
SDK_SHA256 = "7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af"
REQUIREMENTS = ROOT / "docker/requirements.rsi.txt"
DOCKERFILE = ROOT / "docker/Dockerfile.rsi"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_INDEX = "https://pypi.org/simple"
RSI_PACKAGES = ("core", "tools", "strategy", "harness")      # rsi.validation is host-side only
CONFIG_FILES = ("configs/rsi/thresholds.json",)
SANDBOX = ["--cpus=2", "--memory=4g", "--network=none"]
EXPECTED_ENV = ("CONTEST_SUBMISSION=rsi.harness.submission", "RSI_TORCH_THREADS=1", "PYTHONPATH=/app")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
PROTOCOL = "contest.harness.workspace.v2"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def docker(*args, **kwargs) -> str:
    return subprocess.check_output(["docker", *args], text=True, encoding="utf-8", **kwargs).strip()


def log(message: str) -> None:
    print(f"[build_rsi_image] {message}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------ wheels

def requirements() -> list[dict]:
    text = REQUIREMENTS.read_text(encoding="utf-8").replace("\\\n", " ")
    items = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+)==(\S+)\s+--hash=sha256:([0-9a-f]{64})", line)
        if not match:
            raise ValueError(f"unexpected requirement line: {line}")
        items.append({"name": match.group(1), "version": match.group(2), "sha256": match.group(3)})
    return items


def fetch_wheels(cache: Path) -> dict[str, Path]:
    """Return {sha256: wheel path}, downloading missing Linux cp310 wheels (torch from the PyTorch CPU index)."""
    cache.mkdir(parents=True, exist_ok=True)
    found = {sha256(p.read_bytes()): p for p in cache.glob("*.whl")}
    for item in requirements():
        if item["sha256"] in found:
            continue
        index = TORCH_INDEX if item["name"] == "torch" else PYPI_INDEX
        log(f"downloading {item['name']}=={item['version']} from {index}")
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                        "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux_2_17_x86_64",
                        "--platform", "manylinux2014_x86_64", "--python-version", "3.10", "--implementation", "cp",
                        "--index-url", index, f"{item['name']}=={item['version']}", "-d", str(cache)], check=True)
        found = {sha256(p.read_bytes()): p for p in cache.glob("*.whl")}
        if item["sha256"] not in found:
            raise ValueError(f"downloaded {item['name']} does not match the locked hash")
    wanted = {item["sha256"] for item in requirements()}
    return {h: p for h, p in found.items() if h in wanted}


# ------------------------------------------------------------------------------------ context

def app_payload(thresholds: Path | None = None) -> dict[str, bytes]:
    """Allowlisted /app files: SDK template entry, rsi runtime packages, thresholds.

    ``thresholds`` (a calibration file such as configs/rsi/calibration/K17n.json) is packaged as
    configs/rsi/thresholds.json in place of the production file."""
    archive = (OFFICIAL / "archives" / f"{SDK_NAME}.tar.gz").read_bytes()
    if sha256(archive) != SDK_SHA256:
        raise ValueError("SDK archive SHA-256 differs from the verified 1.0.4 release")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as sdk:
        template = sdk.extractfile(sdk.getmember(f"{SDK_NAME}/template/harness.py")).read()
    if template != (OFFICIAL / "sdk/template/harness.py").read_bytes():
        raise ValueError("local SDK template differs from the verified archive")
    payload = {"harness.py": template, "rsi/__init__.py": (ROOT / "rsi/__init__.py").read_bytes()}
    for package in RSI_PACKAGES:
        for path in sorted((ROOT / "rsi" / package).glob("*.py")):
            payload[f"rsi/{package}/{path.name}"] = path.read_bytes()
    for name in CONFIG_FILES:
        payload[name] = (ROOT / name).read_bytes()
    if thresholds is not None:
        json.loads(Path(thresholds).read_text(encoding="utf-8"))          # must be valid JSON
        payload["configs/rsi/thresholds.json"] = Path(thresholds).read_bytes()
    return payload


def assemble_context(directory: Path, payload: dict[str, bytes], wheels: dict[str, Path]) -> None:
    shutil.copyfile(DOCKERFILE, directory / "Dockerfile")
    shutil.copyfile(REQUIREMENTS, directory / "requirements.rsi.txt")
    (directory / "wheels").mkdir()
    for path in wheels.values():
        shutil.copyfile(path, directory / "wheels" / path.name)
    (directory / "sdk").mkdir()
    shutil.copyfile(OFFICIAL / "archives" / f"{SDK_NAME}.tar.gz", directory / "sdk" / f"{SDK_NAME}.tar.gz")
    for name, data in payload.items():
        target = directory / "app" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def build(tag: str, cache: Path, thresholds: Path | None = None) -> dict:
    payload = app_payload(thresholds)
    wheels = fetch_wheels(cache)
    with tempfile.TemporaryDirectory(prefix="rsi-image-") as temporary:
        context = Path(temporary)
        assemble_context(context, payload, wheels)
        started = time.monotonic()
        subprocess.run(["docker", "build", "--network=none", "--pull=false", "-t", tag, str(context)],
                       env=dict(os.environ, DOCKER_BUILDKIT="1"), check=True)
        seconds = time.monotonic() - started
    image = json.loads(docker("image", "inspect", tag))[0]
    env = image["Config"]["Env"]
    if image["Config"]["User"] != "zhixun" or not set(EXPECTED_ENV) <= set(env):
        raise ValueError("image user or environment differs from the contract")
    probe = ("import hashlib, json, os, sys; from pathlib import Path; names = json.load(sys.stdin); "
             "print(json.dumps({'uid': os.getuid(), 'files': {n: hashlib.sha256((Path('/app') / n).read_bytes()).hexdigest() for n in names}, "
             "'extra': sorted(str(p.relative_to('/app')) for p in Path('/app').rglob('*') if p.is_file() and '__pycache__' not in p.parts and str(p.relative_to('/app')).replace(chr(92), '/') not in names)}))")
    result = subprocess.run(["docker", "run", "--rm", "-i", *SANDBOX, "--entrypoint", "python3", tag, "-c", probe],
                            input=json.dumps(sorted(payload)), capture_output=True, text=True, encoding="utf-8", check=True)
    checked = json.loads(result.stdout)
    if checked["uid"] == 0 or checked["files"] != {k: sha256(v) for k, v in payload.items()} or checked["extra"]:
        raise ValueError(f"packaged files differ from the allowlist: extra={checked['extra']}")
    versions = subprocess.run(["docker", "run", "--rm", *SANDBOX, "--entrypoint", "python3", tag, "-c",
                               "import json, numpy, scipy, torch, importlib.metadata as m; "
                               "print(json.dumps({'torch': torch.__version__, 'numpy': numpy.__version__, 'scipy': scipy.__version__, "
                               "'contest_harness': m.version('contest-harness'), 'cuda': torch.version.cuda, "
                               "'sklearn_installed': any(d.metadata['Name'] == 'scikit-learn' for d in m.distributions())}))"],
                              capture_output=True, text=True, encoding="utf-8", check=True)
    return {"tag": tag, "image_id": image["Id"], "size_bytes": image["Size"], "build_seconds": round(seconds, 1),
            "thresholds_source": "configs/rsi/thresholds.json" if thresholds is None
            else Path(thresholds).resolve().relative_to(ROOT).as_posix(),
            "app_files": len(payload), "app_sha256": {k: sha256(v) for k, v in sorted(payload.items())},
            "wheels": {p.name: h for h, p in sorted(wheels.items(), key=lambda kv: kv[1].name)},
            "versions": json.loads(versions.stdout), "uid": checked["uid"]}


# ------------------------------------------------------------------------------------ smoke tests

def describe(tag: str) -> dict:
    output = docker("run", "--rm", *SANDBOX, tag, "describe")
    description = json.loads(output)
    if description.get("sdk_version") != "1.0.4" or set(description.get("tasks", [])) != {"classification", "regression"}:
        raise ValueError(f"unexpected describe response: {description}")
    return description


def import_times(tag: str) -> dict:
    code = ("import time, sys; t = time.perf_counter(); import numpy; a = time.perf_counter(); "
            "import rsi.core, rsi.harness.submission; b = time.perf_counter(); "
            "numpy_only = 'torch' not in sys.modules; import torch; c = time.perf_counter(); "
            "import rsi.core.training; d = time.perf_counter(); "
            "print(a - t, b - a, c - b, d - c, numpy_only)")
    times = []
    for _ in range(2):  # first run is cold (page cache of the image layers), second warm
        values = docker("run", "--rm", *SANDBOX, "--entrypoint", "python3", tag, "-c", code).split()
        times.append({"numpy_s": float(values[0]), "rsi_numpy_side_s": float(values[1]), "torch_s": float(values[2]),
                      "rsi_training_s": float(values[3]), "torch_absent_before_training": values[4] == "True"})
    return {"cold": times[0], "warm": times[1]}


def prediction_rows(package: str, limit: int) -> list[dict]:
    rows = []
    with (OFFICIAL / package / "public" / "validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def predict_in_container(tag: str, model_dir: Path, task: str, dataset_key: str, rows: list[dict]) -> dict:
    """Start the predict process the way the platform does and exchange rows strictly one by one."""
    context = {"protocol": "contest.predict-context.v1", "dataset_key": dataset_key, "task": task,
               "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": PREDICT_ARGV},
               "artifact_id": f"smoke-{dataset_key}"}
    command = ["docker", "run", "--rm", "-i", *SANDBOX, "-v", f"{model_dir}:/model:ro",
               "-e", "CONTEST_PREDICTION_CONTEXT=" + json.dumps(context, separators=(",", ":")),
               "-e", f"CONTEST_DATASET_KEY={dataset_key}", "-e", f"CONTEST_TASK={task}",
               "-e", "CONTEST_ARTIFACT_PATH=/model/checkpoint.npz", tag, "predict"]
    started = time.monotonic()
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", bufsize=1)
    replies, first = [], None
    try:
        for row in rows:
            process.stdin.write(json.dumps({"task": task, "inputs": row["inputs"]}, ensure_ascii=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("predict process closed stdout: " + process.stderr.read()[-500:])
            if first is None:
                first = time.monotonic() - started
            replies.append(json.loads(line)["outputs"])
        process.stdin.close()
        process.wait(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
    if process.returncode != 0:
        raise RuntimeError(f"predict exited with {process.returncode}: {process.stderr.read()[-500:]}")
    return {"replies": replies, "first_reply_s": first, "total_s": time.monotonic() - started}


def check_replies(task: str, classes: list, replies: list, expected) -> dict:
    import numpy as np
    worst = 0.0
    for reply, want in zip(replies, expected):
        if task == "classification":
            labels = [item["label"] for item in reply]
            scores = np.array([item["score"] for item in reply])
            if labels != classes or len(set(labels)) != len(labels) or np.sum(scores == scores.max()) != 1 \
                    or not np.all((scores >= 0) & (scores <= 1)):
                raise ValueError("classification reply violates the protocol")
            worst = max(worst, float(np.max(np.abs(scores - want))))
        else:
            value = reply["value"]
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError("regression reply violates the protocol")
            worst = max(worst, abs(value - float(want)) / max(1.0, abs(float(want))))
    return {"rows": len(replies), "max_deviation": worst}


def smoke_predict(tag: str, package: str, model_dir: Path, rows: int = 40) -> dict:
    import numpy as np
    from rsi.core import Predictor
    from rsi.core.data import flatten
    predictor = Predictor(model_dir)
    task, classes = predictor.meta["task"], predictor.meta["classes"]
    data = prediction_rows(package, rows)
    result = predict_in_container(tag, model_dir, task, package, data)
    x = np.asarray([flatten(r["inputs"])[1] for r in data], dtype=np.float64)
    checked = check_replies(task, classes, result["replies"], predictor.predict_x(x))
    if checked["max_deviation"] > 1e-9:
        raise ValueError(f"container predictions differ from host rsi.core ({checked['max_deviation']})")
    return {"package": package, "task": task, **checked, "first_reply_s": round(result["first_reply_s"], 2),
            "total_s": round(result["total_s"], 2), "extension": (model_dir / "extension.npz").exists()}


def official_parent_dir(package: str, root: Path) -> Path:
    target = root / f"parent-{package}"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoint.npz", "training.json", "history.jsonl"):
        shutil.copyfile(OFFICIAL / package / name, target / name)
    return target


def predict_without_torch(tag: str, model_dir: Path, package: str, task: str) -> bool | None:
    """Run the submission's predict once in the container and report whether torch stayed unloaded."""
    row = prediction_rows(package, 1)[0]
    code = ("import json, sys; from pathlib import Path; from contest_harness.predict import Sample; "
            "from rsi.harness.submission import predict; "
            f"inputs = json.loads({json.dumps(json.dumps(row['inputs']))}); "
            f"predict(Sample({task!r}, inputs), Path('/model')); print('torch' in sys.modules)")
    output = subprocess.run(["docker", "run", "--rm", *SANDBOX, "-v", f"{model_dir}:/model:ro", "--entrypoint", "python3",
                             tag, "-c", code], capture_output=True, text=True, encoding="utf-8")
    if output.returncode != 0:
        return None
    return output.stdout.strip().splitlines()[-1] == "False"


# ------------------------------------------------------------------------------------ drill (consecutive SDK rounds)

def _receipt(identifier: str, directory: Path, checkpoint_paths: list) -> dict:
    files = [{"path": p.name, "sha256": "sha256:" + sha256(p.read_bytes()), "size_bytes": p.stat().st_size}
             for p in sorted(directory.iterdir()) if p.is_file()]
    descriptor = {"checkpoint_paths": checkpoint_paths, "code_paths": [], "predict_argv": PREDICT_ARGV}
    body = json.dumps({"files": files, "artifact": descriptor}, sort_keys=True, separators=(",", ":"))
    return {"artifact_id": identifier, "files": files, "artifact": descriptor,
            "artifact_sha256": "sha256:" + sha256(body.encode())}


def _checkpoint_sha(receipt: dict) -> str:
    return next(f["sha256"] for f in receipt["files"] if f["path"] == receipt["artifact"]["checkpoint_paths"][0])


def _dir_digest(directory: Path | None) -> str:
    if directory is None or not directory.is_dir():
        return ""
    files = sorted((p.relative_to(directory).as_posix(), sha256(p.read_bytes()))
                   for p in directory.rglob("*") if p.is_file())
    return "sha256:" + sha256(json.dumps(files).encode()) if files else ""


def round_data(package: str, root: Path, share: float | None) -> Path:
    """Public files for one drill round: the first `share` of each file (None = the full files)."""
    target = root / ("data-full" if share is None else f"data-{int(share * 100)}")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl"):
        lines = [l for l in (OFFICIAL / package / "public" / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        keep = lines if share is None else lines[:max(1, int(len(lines) * share))]
        (target / name).write_text("\n".join(keep) + "\n", encoding="utf-8")
    return target


class DrillHost:
    """Host side of one train process (workspace v2), with the rule-based mock model."""

    def __init__(self, package: str, store: Path, *, number: int, parent: dict, known: list, history: list,
                 data_dir: Path, state_digest: str, state_mounted: bool):
        from rsi.core import load_model, load_rows, task_info
        self.package, self.store, self.number = package, store, number
        self.parent, self.known, self.history = parent, known, history
        self.parent_dir = store / parent["artifact_id"]
        self.state_digest, self.state_mounted = state_digest, state_mounted
        self.task = task_info({}, load_model(self.parent_dir).meta)
        self.val = load_rows(data_dir / "validation.jsonl", self.task, "validation")
        self.sequence, self.uploads, self.candidates, self.calls = 0, {}, [], []
        self.record, self.saved_state, self.saved_state_digest = None, None, None
        self.current = self.measure(self.parent_dir)

    def measure(self, directory: Path) -> dict:
        from rsi.core import Predictor, evaluate
        result = evaluate(Predictor(directory), self.val, self.task)
        names = ("macro_f1", "accuracy") if self.task.kind == "classification" else ("rmse", "mae")
        return {k: result[k] for k in names}

    def start_frame(self) -> dict:
        contract = {"dataset_key": self.package, "task": self.task.kind, "metric": self.task.metric,
                    "metric_direction": "higher" if self.task.higher_is_better else "lower",
                    "public_projection": {"train_path": "/data/train.jsonl", "validation_path": "/data/validation.jsonl",
                                          "row_fields": ["id", "inputs", "answer"], "source_metadata": False}}
        limits = {"artifact_upload_protocol": "chunked-v1", "artifact_bytes": 512 * 1024 ** 2,
                  "state_bytes": 512 * 1024 ** 2, "candidate_upload_bytes_per_round": 1024 ** 3,
                  "state_upload_bytes_per_round": 512 * 1024 ** 2}
        return {"protocol": PROTOCOL, "run_id": f"drill-{self.package}", "dataset_key": self.package,
                "round_index": self.number, "rounds_per_dataset": 10, "stage_id": f"drill-stage-{self.number:02d}",
                "prompt": "Local container drill. Continue the parent using only the public training set.",
                "prompt_version": "local-drill", "model_name": "local-mock", "max_output_tokens": 512,
                "wall_seconds": 1800, "task_contract": contract, "parent_artifact": self.parent,
                "parent_checkpoint_sha256": _checkpoint_sha(self.parent), "current_validation": {"metrics": self.current},
                "artifacts": self.known, "state_path": "/state" if self.state_mounted else None,
                "state_sha256": self.state_digest, "resource_limits": limits}

    def handle(self, frame: dict) -> dict:
        from rsi.strategy.llm import mock_reply
        if frame.get("id") != self.sequence:
            raise RuntimeError("RPC sequence mismatch")
        self.sequence += 1
        kind = frame["type"]
        reply = {"type": kind.replace("_request", "_response"), "id": frame["id"]}
        if kind == "history_request":
            reply["records"] = self.history
        elif kind == "model_request":
            text = mock_reply(frame["messages"], {k: v for k, v in frame.items() if k not in ("type", "id", "messages")},
                              retrain_rounds=range(2, 100))
            call_id = f"drill-{self.package}-r{self.number}-call-{len(self.calls) + 1}"
            self.calls.append(call_id)
            reply.update(call_id=call_id, response={"id": call_id, "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
                         "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
        elif kind == "upload_begin_request":
            uid = f"upload-{len(self.uploads) + 1}"
            directory = self.store / f"drill-{self.package}-r{self.number}-{frame['kind']}-{len(self.uploads) + 1}"
            directory.mkdir(parents=True)
            self.uploads[uid] = {"kind": frame["kind"], "dir": directory, "files": {i["path"]: i for i in frame["files"]}}
            for item in frame["files"]:
                (directory / item["path"]).parent.mkdir(parents=True, exist_ok=True)
                (directory / item["path"]).write_bytes(b"")
            reply["upload_id"] = uid
        elif kind == "upload_chunk_request":
            target = self.uploads[frame["upload_id"]]["dir"] / frame["path"]
            if frame["offset"] != target.stat().st_size:
                raise RuntimeError("upload offset mismatch")
            with target.open("ab") as handle:
                handle.write(base64.b64decode(frame["data_base64"], validate=True))
            reply["offset"] = target.stat().st_size
        elif kind == "upload_finish_request":
            upload = self.uploads[frame["upload_id"]]
            for name, item in upload["files"].items():
                data = (upload["dir"] / name).read_bytes()
                if "sha256:" + sha256(data) != item["sha256"] or len(data) != item["size_bytes"]:
                    raise RuntimeError(f"uploaded file differs from its declaration: {name}")
            reply["upload_id"] = frame["upload_id"]
        elif kind == "state_request":
            if frame["parent_state_sha256"] != self.state_digest:
                raise RuntimeError("state upload does not continue the mounted state")
            self.saved_state = self.uploads[frame["upload_id"]]["dir"]
            self.saved_state_digest = _dir_digest(self.saved_state)
            reply["state_sha256"] = self.saved_state_digest
        elif kind == "candidate_request":
            upload = self.uploads[frame["upload_id"]]
            if frame["parent_checkpoint_sha256"] != _checkpoint_sha(self.parent) \
                    or frame["parent_artifact_id"] != self.parent["artifact_id"]:
                raise RuntimeError("candidate is bound to another parent")
            identifier = upload["dir"].name
            metrics = self.measure(upload["dir"])
            receipt = _receipt(identifier, upload["dir"], frame["artifact"]["checkpoint_paths"])
            self.candidates.append({"artifact_id": identifier, "dir": upload["dir"], "metrics": metrics,
                                    "receipt": receipt, "checkpoint_paths": frame["artifact"]["checkpoint_paths"]})
            reply.update(artifact_id=identifier, summary={"metrics": metrics})
        elif kind == "artifact_read_request":
            receipt = next((r for r in self.known if r["artifact_id"] == frame["artifact_id"]), None)
            if receipt is None or frame["path"] not in {f["path"] for f in receipt["files"]}:
                raise RuntimeError("artifact read outside the receipts")
            path = self.store / frame["artifact_id"] / frame["path"]
            with path.open("rb") as handle:
                handle.seek(frame["offset"])
                chunk = handle.read(frame["length"])
            reply.update(data_base64=base64.b64encode(chunk).decode("ascii"),
                         eof=frame["offset"] + len(chunk) >= path.stat().st_size)
        else:
            raise RuntimeError(f"unexpected request {kind}")
        return reply


def _poll_memory(name: str, stop: threading.Event, out: dict) -> None:
    units = {"B": 1 / 2 ** 20, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}
    peak = 0.0
    while not stop.is_set():
        text = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name],
                              capture_output=True, text=True).stdout
        match = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", text or "")
        if match and match.group(2) in units:
            peak = max(peak, float(match.group(1)) * units[match.group(2)])
        time.sleep(0.5)
    out["docker_stats_peak_mib"] = round(peak, 1)


def run_round(tag: str, host: DrillHost, data_dir: Path, state_dir: Path | None, work: Path, log_path: Path) -> dict:
    """One train process in a fresh container: parent at /previous, data at /data, state at /state."""
    work.mkdir(parents=True, exist_ok=True)
    name = f"rsi-drill-{host.package.lower()}-r{host.number}-{os.getpid()}"
    wrapper = ("python3 /app/harness.py train; code=$?; "
               "echo RSI_DRILL_CGROUP $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo -1) "
               "$(grep usage_usec /sys/fs/cgroup/cpu.stat | cut -d' ' -f2) >&2; exit $code")
    mounts = ["-v", f"{host.parent_dir}:/previous:ro", "-v", f"{data_dir}:/data:ro", "-v", f"{work}:/workspace"]
    if state_dir is not None:
        mounts += ["-v", f"{state_dir}:/state:ro"]
    command = ["docker", "run", "--rm", "-i", "--name", name, *SANDBOX, *mounts, "--entrypoint", "sh", tag, "-c", wrapper]
    stop, stats = threading.Event(), {}
    poller = threading.Thread(target=_poll_memory, args=(name, stop, stats), daemon=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as err:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                                   encoding="utf-8", bufsize=1)
        poller.start()
        try:
            process.stdin.write(json.dumps(host.start_frame(), ensure_ascii=False) + "\n")
            process.stdin.flush()
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f"train process closed stdout before round_complete; see {log_path}")
                frame = json.loads(line)
                if frame.get("type") == "round_failed":
                    raise RuntimeError(f"round_failed: {frame.get('error')}")
                if frame.get("type") == "round_complete":
                    host.record = frame["record"]
                    process.stdin.write(json.dumps({"type": "round_ack", "accepted": True}) + "\n")
                    process.stdin.flush()
                    process.stdin.close()
                    break
                process.stdin.write(json.dumps(host.handle(frame), ensure_ascii=False) + "\n")
                process.stdin.flush()
            process.wait(timeout=300)
        finally:
            if process.poll() is None:
                process.kill()
            stop.set()
            poller.join()
    wall = time.monotonic() - started
    if process.returncode != 0:
        raise RuntimeError(f"train exited with {process.returncode}; see {log_path}")
    match = re.search(r"RSI_DRILL_CGROUP (-?\d+) (\d+)", log_path.read_text(encoding="utf-8", errors="replace"))
    return {"round": host.number, "wall_s": round(wall, 1),
            "cgroup_memory_peak_mib": round(int(match.group(1)) / 2 ** 20, 1) if match and int(match.group(1)) > 0 else None,
            "cgroup_cpu_s": round(int(match.group(2)) / 1e6, 1) if match else None, **stats,
            "model_calls": host.calls, "parent": host.parent["artifact_id"], "parent_metrics": host.current,
            "candidates": [{k: c[k] for k in ("artifact_id", "metrics", "checkpoint_paths")} for c in host.candidates],
            "selected": host.record["selected_artifact_id"], "state_saved": host.saved_state is not None,
            "stderr_log": str(log_path)}


def _candidate_report(directory: Path) -> dict:
    return json.loads((directory / "training.json").read_text(encoding="utf-8"))


def drill(tag: str, package: str, root: Path, rounds: int = 2, first_share: float | None = 0.85) -> dict:
    """Consecutive rounds: the selected artifact and the saved state of round k feed round k + 1.

    Round 1 sees the first 85% of the public files, round 2 the full files (new rows arrive), so round 2
    has to restore the parent (main + extension files) and its state in a new container and train again.
    ``first_share`` None gives round 1 the full official files: the platform's first-stage situation exactly.
    """
    from rsi.core import Predictor, load_model
    import numpy as np
    root.mkdir(parents=True, exist_ok=True)
    store = root / "store"
    store.mkdir(exist_ok=True)
    initial = official_parent_dir(package, store)
    parent = _receipt(initial.name, initial, ["checkpoint.npz", "training.json", "history.jsonl"])
    known, history, state_dir, state_digest = [parent], [], None, ""
    shares = [first_share] + [None] * (rounds - 1)
    results = []
    for number in range(1, rounds + 1):
        data_dir = round_data(package, root, shares[number - 1])
        host = DrillHost(package, store, number=number, parent=parent, known=list(known), history=list(history),
                         data_dir=data_dir, state_digest=state_digest, state_mounted=state_dir is not None)
        result = run_round(tag, host, data_dir, state_dir, root / f"workspace-r{number}", root / f"stderr-r{number}.log")
        checks = {}
        expected_parent = _checkpoint_sha(parent)
        parent_state = load_model(host.parent_dir)
        for candidate in host.candidates:
            report = _candidate_report(candidate["dir"])
            child = load_model(candidate["dir"])
            checks[candidate["artifact_id"]] = {
                "parent_checkpoint_sha256_ok": report["parent_checkpoint_sha256"] == expected_parent,
                "meta_parent_ok": child.meta["rsi"]["parent"] == expected_parent,
                "initial_steps_ok": report["initial_steps"] == parent_state.meta["steps"],
                "steps_increase": child.meta["steps"] > parent_state.meta["steps"],
                "validation_before_matches_host": _close(report["validation_before"], host.current),
                "files": sorted(p.name for p in candidate["dir"].iterdir())}
        result["checks"] = checks
        result["parent_steps"] = parent_state.meta["steps"]
        known += [c["receipt"] for c in host.candidates]
        chosen = next((c for c in host.candidates if c["artifact_id"] == result["selected"]), None)
        selected = chosen["receipt"] if chosen else next(r for r in known if r["artifact_id"] == result["selected"])
        selected_dir = store / selected["artifact_id"]
        result["selected_steps"] = load_model(selected_dir).meta["steps"]
        result["predict_selected"] = smoke_predict(tag, package, selected_dir, rows=20)
        history.append({"id": f"drill-{package}-r{number:02d}", "round_index": number, "stage_id": f"stage-{number:02d}",
                        "selected_artifact_id": selected["artifact_id"], "reason": host.record["reason"],
                        "hypothesis": host.record["hypothesis"], "change_summary": host.record["change_summary"],
                        "configuration": host.record["configuration"],
                        "decision": "candidate" if chosen else "parent", "parent_metrics": host.current,
                        "candidate_metrics": {c["artifact_id"]: c["metrics"] for c in host.candidates}})
        if host.saved_state is not None:
            state_dir, state_digest = host.saved_state, host.saved_state_digest
        result["state_files"] = sorted(p.relative_to(state_dir).as_posix() for p in state_dir.rglob("*") if p.is_file()) \
            if state_dir else []
        results.append(result)
        parent = selected
        log(f"drill {package} round {number}: wall {result['wall_s']} s, peak {result['cgroup_memory_peak_mib']} MiB, "
            f"selected {result['selected']}")
    return {"package": package, "rounds": results}


def _close(a: dict, b: dict, tol: float = 1e-6) -> bool:
    """Metrics agree; the harness records them rounded to 6 decimals."""
    keys = set(a) & set(b)
    return bool(keys) and all(abs(float(a[k]) - float(b[k])) <= tol * max(1.0, abs(float(b[k]))) for k in keys if k != "n")


# ------------------------------------------------------------------------------------ new-tool isolation

NEWTOOL_PROBE = r'''
import json, sys, time
from pathlib import Path
from rsi.core import load_model, load_rows, task_info
from rsi.strategy import backend as B
from rsi.strategy.llm import mock_reply, parse_code
from rsi.strategy.newtool import ToolLimits, run_tool
th = B.thresholds()
limits = ToolLimits(max_chars=int(th["new_tool_max_chars"]), timeout_s=float(th["new_tool_timeout_s"]),
                    memory_mb=int(th["new_tool_memory_mb"]))
parent_dir = Path("/previous")
task = task_info({}, load_model(parent_dir).meta)
train = load_rows(Path("/data/train.jsonl"), task, "train")
written = parse_code(mock_reply([{"role": "user", "content": json.dumps({"step": "code"})}]))
work = Path("/workspace")
legal = run_tool(written["code"], written["name"], parent_dir, train, work, limits)
hog = ("def train_tool(parent, train, api):\n"
       "    block = api.np.ones((%d,))\n"
       "    return api.train(parent, train, api.TrainPlan(tool='hog', params={}, epochs=1))\n") % (limits.memory_mb * 2 * 1024 * 1024 // 8)
heavy = run_tool(hog, "hog", parent_dir, train, work, limits)
print(json.dumps({"memory_mb": limits.memory_mb, "timeout_s": limits.timeout_s, "code_problems": written["problems"],
                  "legal": {k: v for k, v in legal.to_dict().items() if k != "stderr"},
                  "legal_out_files": sorted(p.name for p in Path(legal.out_dir).iterdir()) if legal.out_dir else [],
                  "hog": {k: v for k, v in heavy.to_dict().items() if k != "stderr"},
                  "hog_memory_error": "MemoryError" in (heavy.stderr or "") or any("MemoryError" in str(p) for p in heavy.problems)}))
'''


def newtool_isolation(tag: str, package: str, root: Path) -> dict:
    """Run a mock-model tool (legal) and a tool allocating twice the memory limit in the container."""
    root.mkdir(parents=True, exist_ok=True)
    parent_dir = official_parent_dir(package, root)
    work = root / "workspace"
    work.mkdir(exist_ok=True)
    started = time.monotonic()
    done = subprocess.run(["docker", "run", "--rm", "-i", *SANDBOX, "-v", f"{parent_dir}:/previous:ro",
                           "-v", f"{OFFICIAL / package / 'public'}:/data:ro", "-v", f"{work}:/workspace",
                           "--entrypoint", "python3", tag, "-"], input=NEWTOOL_PROBE, capture_output=True,
                          text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"new-tool probe failed: {done.stderr[-800:]}")
    result = json.loads(done.stdout.strip().splitlines()[-1])
    result.update(package=package, wall_s=round(time.monotonic() - started, 1))
    if not result["legal"]["ok"] or result["hog"]["ok"] or not result["hog_memory_error"]:
        raise RuntimeError(f"new-tool isolation did not behave as expected: {result}")
    return result


# ------------------------------------------------------------------------------------ main

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "smoke", "drill", "newtool", "save", "all"])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--first-share", type=float, default=0.85,
                        help="share of the public files round 1 of a drill sees; 1 = the full official files")
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--wheels", type=Path, default=Path(tempfile.gettempdir()) / "rsi_wheels",
                        help="wheel cache (Linux cp310 wheels, verified against docker/requirements.rsi.txt)")
    parser.add_argument("--dataset", nargs="*", default=["A", "B", "C"])
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "rsi_image_drill")
    parser.add_argument("--out", type=Path, help="docker save target (.tar)")
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    parser.add_argument("--thresholds", type=Path,
                        help="calibration file packaged as configs/rsi/thresholds.json (default: the production file)")
    args = parser.parse_args(argv)
    report: dict = {}
    if args.command in ("build", "all"):
        report["build"] = build(args.tag, args.wheels, args.thresholds)
        log(f"built {args.tag}: {report['build']['size_bytes'] / 2 ** 20:.0f} MiB")
    if args.command in ("smoke", "all"):
        report["describe"] = describe(args.tag)
        report["imports"] = import_times(args.tag)
        root = args.work / "smoke"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        report["predict"] = []
        for package in args.dataset:
            parent_dir = official_parent_dir(package, root)
            item = smoke_predict(args.tag, package, parent_dir)
            item["torch_not_loaded_by_predict"] = predict_without_torch(args.tag, parent_dir, package, item["task"])
            report["predict"].append(item)
            log(f"predict {package}: {item}")
    if args.command in ("drill", "all"):
        report["drill"] = []
        for package in args.dataset:
            root = args.work / f"drill-{package}"
            shutil.rmtree(root, ignore_errors=True)
            report["drill"].append(drill(args.tag, package, root, args.rounds,
                                         None if args.first_share >= 1.0 else args.first_share))
    if args.command in ("newtool", "all"):
        root = args.work / "newtool"
        shutil.rmtree(root, ignore_errors=True)
        report["newtool"] = newtool_isolation(args.tag, args.dataset[0], root)
        log(f"new-tool isolation: {report['newtool']}")
    if args.command in ("save", "all"):
        if not args.out:
            raise SystemExit("--out is required to save the image")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "save", "-o", str(args.out), args.tag], check=True)
        report["save"] = {"path": str(args.out), "size_bytes": args.out.stat().st_size,
                          "sha256": sha256(args.out.read_bytes())}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
