"""Container executor of the local platform simulator: each round's ``train`` runs in a fresh container of the
submitted image instead of a host process.

The host side stays the simulator's (rsi.validation.simulator._Session answers the history, model, upload,
state, candidate and artifact-read frames; candidates and hidden rows are measured on the host with rsi.core).
Only the train process changes: the image's own entry (``python3 /app/harness.py train``) runs in
``docker run --cpus=2 --memory=4g --network=none`` as the image's non-root user, with the platform's mounts:

    /previous                read-only  the parent artifact (exactly the files of its receipt)
    /data/train.jsonl        read-only  the stage's cumulative public training file
    /data/validation.jsonl   read-only  the stage's cumulative public validation file
    /state                   read-only  the state saved by the latest round that saved one (absent before)
    /workspace               writable   the round's work directory (<run>/round_NN/work)

The start frame names these container paths (public projection, state path); everything else in it is the
simulator's frame. The container gets no host environment: only variables given to the executor, and never one
whose name contains KEY, TOKEN or SECRET or whose value holds a known secret. The docker client runs without
such variables too. A shell wrapper prints the container's cgroup readings (memory.peak, cpu.stat usage_usec)
to stderr after the train process exits; they become the round's CPU seconds and memory peak. The container
runs by image id, so a tag moved during the run cannot change the code between rounds.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shlex
import subprocess
import tarfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .simulator import SimulationError

SANDBOX = ("--cpus=2", "--memory=4g", "--network=none")
DEFAULT_ENTRY = ("python3", "/app/harness.py")
MARKER = "RSI_SIM_CGROUP"
DATA_TRAIN, DATA_VALIDATION, STATE, PREVIOUS, WORKSPACE = (
    "/data/train.jsonl", "/data/validation.jsonl", "/state", "/previous", "/workspace")
_FORBIDDEN = re.compile("KEY|TOKEN|SECRET", re.IGNORECASE)
_CGROUP = re.compile(MARKER + r" (-?\d+)(?: (\d+))?")


class ContainerError(RuntimeError):
    """The image cannot be used as a platform submission (missing, or root user)."""


# --------------------------------------------------------------------------------------------- environment

def forbidden_name(name: str) -> bool:
    """Credential-like variable names never reach a container."""
    return bool(_FORBIDDEN.search(name))


def container_env(env: dict | None, secrets=()) -> tuple[dict, list[str]]:
    """(variables allowed into the container, names dropped): no KEY/TOKEN/SECRET names, no secret values."""
    secrets = [s for s in secrets if s]
    allowed, dropped = {}, []
    for name, value in (env or {}).items():
        value = str(value)
        if forbidden_name(name) or any(s in value or s in name for s in secrets):
            dropped.append(name)
        else:
            allowed[name] = value
    return allowed, sorted(dropped)


def client_env(environ=None) -> dict:
    """Environment of the docker client process: the host's, without credential-like variables."""
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if not forbidden_name(k)}


# --------------------------------------------------------------------------------------------- container spec

@dataclass
class Mount:
    source: Path        # host path
    target: str         # container path
    read_only: bool = True


@dataclass
class ContainerSpec:
    name: str
    image: str                                  # image id (or tag)
    mounts: list[Mount]
    entry: list[str]                            # the image's train command, e.g. python3 /app/harness.py train
    env: dict = field(default_factory=dict)
    sandbox: tuple = SANDBOX


def wrapper_script(entry: list[str]) -> str:
    """Run the image's train command, then print the container's cgroup memory peak and CPU microseconds."""
    command = " ".join(shlex.quote(part) for part in entry)
    return (f"{command}; code=$?; echo {MARKER} $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo -1) "
            f"$(grep usage_usec /sys/fs/cgroup/cpu.stat 2>/dev/null | cut -d' ' -f2) >&2; exit $code")


def docker_argv(spec: ContainerSpec, docker: str = "docker") -> list[str]:
    argv = [docker, "run", "--rm", "-i", "--name", spec.name, *spec.sandbox]
    for mount in spec.mounts:
        source = str(mount.source)
        if any(c in source for c in ',"') or any(c in mount.target for c in ',"'):
            raise ContainerError(f"mount path not usable with --mount: {mount.target}")
        argv += ["--mount", f"type=bind,source={source},target={mount.target}" + (",readonly" if mount.read_only else "")]
    for name, value in sorted(spec.env.items()):
        if forbidden_name(name):            # container_env already dropped these; the check stays here as well
            raise ContainerError(f"credential-like variable {name} refused")
        argv += ["-e", f"{name}={value}"]
    return argv + ["--entrypoint", "sh", spec.image, "-c", wrapper_script(spec.entry)]


def parse_cgroup(text: str) -> dict:
    """The last cgroup line of a round's stderr log: memory peak (MiB) and CPU seconds, None when unavailable."""
    found = _CGROUP.findall(text or "")
    if not found:
        return {"memory_peak_mib": None, "cpu_s": None}
    memory, usec = found[-1]
    return {"memory_peak_mib": round(int(memory) / 2 ** 20, 1) if int(memory) > 0 else None,
            "cpu_s": round(int(usec) / 1e6, 3) if usec else None}


def container_frame(frame: dict, *, state: bool) -> dict:
    """The start frame as the container sees it: public files under /data, saved state at /state."""
    frame = json.loads(json.dumps(frame))
    projection = frame["task_contract"]["public_projection"]
    projection["train_path"], projection["validation_path"] = DATA_TRAIN, DATA_VALIDATION
    frame["state_path"] = STATE if state else None
    return frame


class DockerRunner:
    """Starts a container with the docker client; ``stop`` removes it even when the client was killed."""

    def __init__(self, docker: str = "docker"):
        self.docker = docker

    def start(self, spec: ContainerSpec, stderr) -> subprocess.Popen:
        return subprocess.Popen(docker_argv(spec, self.docker), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, encoding="utf-8", bufsize=1, env=client_env())

    def stop(self, spec: ContainerSpec) -> None:
        subprocess.run([self.docker, "rm", "-f", spec.name], capture_output=True, env=client_env())


# --------------------------------------------------------------------------------------------- image metadata

def inspect_image(image: str, docker: str = "docker") -> dict:
    """Facts about a local image: id, tags, creation time, platform, size, user, entry, submission module."""
    try:
        text = subprocess.run([docker, "image", "inspect", image], capture_output=True, text=True, encoding="utf-8",
                              check=True, env=client_env()).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContainerError(f"image {image} is not available locally ({type(error).__name__})") from None
    data = json.loads(text)[0]
    config = data.get("Config") or {}
    env = dict(item.split("=", 1) for item in config.get("Env") or [] if "=" in item)
    return {"tag": image, "image_id": data["Id"], "repo_tags": data.get("RepoTags") or [],
            "created": data.get("Created"), "os": data.get("Os"), "architecture": data.get("Architecture"),
            "size_bytes": data.get("Size"), "user": config.get("User") or "",
            "entrypoint": list(config.get("Entrypoint") or []), "submission": env.get("CONTEST_SUBMISSION")}


def archive_info(path: str | Path, image_id: str | None = None) -> dict:
    """sha256 and size of a ``docker save`` archive, and whether it holds the image with ``image_id``.

    The image id is the config digest (classic image store, manifest.json "Config") or the digest of the image
    index (containerd image store, index.json "manifests"); either one names the image's content."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    configs, indexes = [], []
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            name = member.name.lstrip("./")
            if name == "manifest.json":
                for item in json.loads(archive.extractfile(member).read().decode("utf-8")):
                    configs.append("sha256:" + Path(str(item.get("Config", ""))).name.split(".")[0])
            elif name == "index.json":
                indexes += [str(m.get("digest")) for m in json.loads(archive.extractfile(member).read()).get("manifests", [])]
    return {"file": path.name, "size_bytes": path.stat().st_size, "sha256": "sha256:" + digest.hexdigest(),
            "config_digests": configs, "index_digests": indexes,
            "matches_image": None if image_id is None else image_id in configs + indexes}


def _non_root(user: str) -> bool:
    name = (user or "").split(":")[0]
    return bool(name) and name not in ("root", "0")


# --------------------------------------------------------------------------------------------- executor

class ImageExecutor:
    """Runs each simulator round's train process in a fresh container of one image (``run(..., executor=...)``)."""

    def __init__(self, image: str, *, metadata: dict | None = None, runner=None, env: dict | None = None,
                 secrets=(), docker: str = "docker", sandbox: tuple = SANDBOX):
        self.metadata = dict(metadata if metadata is not None else inspect_image(image, docker))
        if not _non_root(self.metadata.get("user", "")):
            raise ContainerError("the image must run as a non-root user (Dockerfile USER), as the platform does")
        self.image = self.metadata.get("image_id") or image
        self.entry = list(self.metadata.get("entrypoint") or DEFAULT_ENTRY) + ["train"]
        self.runner = runner or DockerRunner(docker)
        self.sandbox = tuple(sandbox)
        self.secrets = [s for s in secrets if s]
        self.env, self.dropped_env = container_env(env, self.secrets)

    def describe(self) -> dict:
        """Image block of run.json (no local paths)."""
        return {**self.metadata, "sandbox": list(self.sandbox), "entry": self.entry,
                "env_names": sorted(self.env), "env_dropped": self.dropped_env}

    def spec(self, sim, number: int, stage: int, parent_dir: Path, work: Path) -> ContainerSpec:
        info = sim.stream["stages"][stage - 1]
        mounts = [Mount(Path(parent_dir).resolve(), PREVIOUS),
                  Mount(Path(info["train"]).resolve(), DATA_TRAIN),
                  Mount(Path(info["validation"]).resolve(), DATA_VALIDATION),
                  Mount(Path(work).resolve(), WORKSPACE, read_only=False)]
        if sim.state_dir is not None:
            mounts.append(Mount(Path(sim.state_dir).resolve(), STATE))
        name = re.sub(r"[^a-z0-9_.-]+", "-", f"rsi-sim-{sim.stream['dataset_key']}-r{number:02d}-{os.getpid()}-"
                                             f"{uuid.uuid4().hex[:6]}".lower())
        spec = ContainerSpec(name=name, image=self.image, mounts=mounts, entry=self.entry, env=dict(self.env),
                             sandbox=self.sandbox)
        argv = " ".join(docker_argv(spec))
        if any(secret in argv for secret in self.secrets):
            raise ContainerError("a secret would reach the container command line")
        return spec

    def run_train(self, sim, *, number: int, stage: int, frame: dict, session, parent_dir: Path, work: Path,
                  log: Path) -> dict:
        """One round's train process in a container; frames are answered by ``session`` (the simulator host)."""
        spec = self.spec(sim, number, stage, parent_dir, work)
        frame = container_frame(frame, state=sim.state_dir is not None)
        started = time.monotonic()
        outcome = {"status": "failed", "error": None}
        exit_code = None
        with Path(log).open("w", encoding="utf-8") as err:
            proc = self.runner.start(spec, err)
            lines: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: ([lines.put(x) for x in proc.stdout], lines.put(None)), daemon=True).start()
            try:
                proc.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                while True:
                    left = sim.timeout - (time.monotonic() - started)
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
                exit_code = proc.returncode
                outcome = {"status": "ok" if exit_code == 0 else "failed",
                           "error": None if exit_code == 0 else f"exit code {exit_code}"}
            except Exception as error:
                self._stop(spec, proc)
                if getattr(error, "fatal", False):      # e.g. the live-model spend cap: stop the whole run
                    raise
                outcome = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
            finally:
                if proc.poll() is None:
                    self._stop(spec, proc)
        seconds = time.monotonic() - started
        readings = parse_cgroup(Path(log).read_text(encoding="utf-8", errors="replace"))
        container = {"name": spec.name, "exit_code": proc.returncode if exit_code is None else exit_code, **readings,
                     "wall_s": round(seconds, 2)}
        return {"outcome": outcome, "cpu_train_s": readings["cpu_s"] or 0.0, "wall_s": seconds, "container": container}

    def _stop(self, spec: ContainerSpec, proc) -> None:
        self.runner.stop(spec)
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass

    def annotate(self, result: dict, model_name: str) -> None:
        """Image metadata and per-round container readings in run.json (existing keys unchanged)."""
        rows = [{"round": e["round_index"], **e["container"]} for e in result["entries"] if e.get("container")]
        peaks = [r["memory_peak_mib"] for r in rows if r["memory_peak_mib"] is not None]
        result["image"] = self.describe()
        result["model_name"] = model_name
        result["resources"].update(container_cpu_s=round(sum(r["cpu_s"] or 0.0 for r in rows), 3),
                                   container_memory_peak_mib=max(peaks) if peaks else None,
                                   container_rounds=rows)
