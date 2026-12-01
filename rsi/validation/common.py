"""Shared helpers of the local validation framework: config, JSONL, digests, process metering."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STREAMS_CONFIG = ROOT / "configs" / "rsi" / "streams.json"
SEALED_CONFIG = ROOT / "configs" / "rsi" / "sealed.json"

# Environment variables that carry credentials; they never reach a child process of the simulator.
SECRET_ENV = ("PYTRIO_API_KEY", "ZHIXUN_LLM_API_KEY", "OPENAI_API_KEY", "SWANLAB_API_KEY", "RSI_LLM_API_KEY")


def dump(value) -> str:
    """Compact deterministic JSON text."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=True)


def write_json(path: Path, value, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False, sort_keys=False) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def manifest(root: Path) -> list[dict]:
    """File manifest of a directory in the platform's shape (path, size_bytes, sha256), sorted by path."""
    root = Path(root)
    return [{"path": f.relative_to(root).as_posix(), "size_bytes": f.stat().st_size, "sha256": sha256_file(f)}
            for f in sorted(root.rglob("*")) if f.is_file()]


def dir_digest(root: Path | None) -> str:
    """Digest of a directory's content (empty string for a missing or empty directory)."""
    if root is None or not Path(root).is_dir():
        return ""
    files = manifest(Path(root))
    return sha256_bytes(dump(files).encode()) if files else ""


def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    return count


def load_config(path: Path | None = None) -> dict:
    return read_json(path or STREAMS_CONFIG)


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def child_env(extra: dict | None = None, threads: int = 1) -> dict:
    """Environment for a child process: UTF-8 stdio, bounded threads, no credentials."""
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads), "BASELINE_CPU_THREADS": str(threads)})
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


class CpuMeter:
    """Sample the CPU seconds of a child process tree (user + system) until it ends.

    A child that exits between two samples is lost for the tree part, so the figure is a lower bound for
    grandchildren and exact enough for the process itself (the last sample precedes exit by < interval).
    """

    def __init__(self, pid: int, interval: float = 0.05):
        self.pid, self.interval = pid, interval
        self.seconds = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._peak: dict[int, float] = {}

    def _run(self):
        try:
            import psutil
        except ImportError:  # pragma: no cover - psutil is installed on the dev machine
            return
        try:
            main = psutil.Process(self.pid)
        except psutil.Error:
            return
        while not self._stop.is_set():
            try:
                procs = [main] + main.children(recursive=True)
            except psutil.Error:
                break
            for proc in procs:
                try:
                    times = proc.cpu_times()
                    self._peak[proc.pid] = max(self._peak.get(proc.pid, 0.0), times.user + times.system)
                except psutil.Error:
                    pass
            self.seconds = sum(self._peak.values())
            time.sleep(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        self.seconds = sum(self._peak.values())
