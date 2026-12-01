"""Container executor without docker: a fake runner starts fake_container.py (official SDK, tiny harness) in place
of ``docker run``. Covers frame routing, mounts and state carry-over, env scrubbing, cgroup readings, the run.json
schema of an image run, the upload's image config and record texts, and the image CLI's guards."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from rsi.validation import run  # noqa: E402
from rsi.validation.common import load_config, resolve  # noqa: E402
from rsi.validation.container import (MARKER, ContainerError, ImageExecutor, archive_info, client_env,  # noqa: E402
                                      container_env, container_frame, docker_argv, forbidden_name, parse_cgroup)
from rsi.validation.scoring import harness_stats, score  # noqa: E402
from rsi.validation.simulator import MockLLM  # noqa: E402
from scripts import rsi_image_live as cli  # noqa: E402
from scripts import rsi_swanlab_upload as up  # noqa: E402

KEY = "sk-image-test-SECRET-0123456789"
META = {"tag": "fake:image", "image_id": "sha256:" + "ab" * 32, "repo_tags": ["fake:image"], "created": "2026-11-27",
        "os": "linux", "architecture": "amd64", "size_bytes": 1, "user": "zhixun",
        "entrypoint": ["python3", "/app/harness.py"], "submission": "rsi.validation.dummy_harness"}
ENTRY_KEYS = {"id", "round_index", "stage", "status", "error", "decision", "parent_artifact_id", "selected_artifact_id",
              "candidate_artifact_ids", "parent_metrics", "candidate_metrics", "undeclared_files", "declaration",
              "record", "model_calls", "history_reads", "state_saved", "cpu_train_s", "cpu_predict_s", "wall_s"}
RUN_KEYS = {"harness", "llm", "stream", "source", "split", "seed", "task", "rounds", "round_stage", "run_dir", "entries",
            "stages", "terminal", "resources", "rounds_failed", "final_artifact"}


class FakeRunner:
    """Starts fake_container.py with the spec's mounts instead of docker; records specs and removals."""

    def __init__(self, mode="round", usec=4_500_000, memory=123 * 2 ** 20):
        self.mode, self.usec, self.memory = mode, usec, memory
        self.specs, self.stopped = [], []

    def start(self, spec, stderr):
        self.specs.append(spec)
        sdk = resolve(load_config()["sdk_dir"])
        # Like a container: no host variables except what the interpreter needs to start, plus the spec's env.
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if k in os.environ}
        env.update(spec.env)
        env.update(FAKE_MOUNTS=json.dumps({m.target: str(m.source) for m in spec.mounts}), FAKE_MODE=self.mode,
                   FAKE_USEC=str(self.usec), FAKE_MEMORY=str(self.memory), PYTHONPATH=os.pathsep.join([str(sdk), str(ROOT)]),
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        return subprocess.Popen([sys.executable, str(HERE / "fake_container.py")], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8", bufsize=1, env=env)

    def stop(self, spec):
        self.stopped.append(spec.name)


def observed(result, number):
    return json.loads((Path(result["run_dir"]) / f"round_{number:02d}" / "work" / "observed.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def image_run(twin_stream, tmp_path_factory):
    """Two rounds of the twin stream through the executor with the fake runner (a key is set on the host)."""
    old = os.environ.get("PYTRIO_API_KEY")
    os.environ["PYTRIO_API_KEY"] = KEY
    try:
        runner = FakeRunner()
        executor = ImageExecutor("fake:image", metadata=META, runner=runner, secrets=[KEY],
                                 env={"RSI_NOTE": "x", "X_TOKEN": "y", "LEAK": "a" + KEY})
        result = run("rsi.validation.dummy_harness", twin_stream, MockLLM(), rounds=2,
                     run_dir=tmp_path_factory.mktemp("image") / "run", executor=executor, model_name="fake-model")
    finally:
        if old is None:
            os.environ.pop("PYTRIO_API_KEY", None)
        else:
            os.environ["PYTRIO_API_KEY"] = old
    return result, runner


def test_frames_are_routed_to_the_host_and_state_is_carried(image_run):
    result, runner = image_run
    first, second = result["entries"]
    assert result["rounds_failed"] == [] and [e["decision"] for e in result["entries"]] == ["candidate", "parent"]
    assert second["parent_artifact_id"] == first["selected_artifact_id"] == first["candidate_artifact_ids"][0]
    for entry in result["entries"]:
        assert entry["history_reads"] == 1 and entry["state_saved"]
        assert entry["record"]["model_call_ids"] == [c["call_id"] for c in entry["model_calls"]] and entry["model_calls"]
        candidate = entry["candidate_metrics"][entry["candidate_artifact_ids"][0]]
        assert candidate["all"] == entry["parent_metrics"]["all"]          # a byte copy measures like its parent
    one, two = observed(result, 1), observed(result, 2)
    assert one["train_path"] == "/data/train.jsonl" and one["validation_path"] == "/data/validation.jsonl"
    assert one["state_path"] is None and one["state_note"] is None
    assert two["state_path"] == "/state" and two["state_note"] == "round 1"
    assert one["model_name"] == "fake-model" and one["train_rows"] > 0
    assert one["targets"] == ["/data/train.jsonl", "/data/validation.jsonl", "/previous", "/workspace"]
    assert two["targets"] == ["/data/train.jsonl", "/data/validation.jsonl", "/previous", "/state", "/workspace"]
    store = Path(result["run_dir"]) / "store"
    assert two["previous_files"] == sorted(p.name for p in (store / first["selected_artifact_id"]).iterdir())
    assert [m.read_only for m in runner.specs[1].mounts] == [True, True, True, False, True]
    assert runner.stopped == []


def test_container_gets_no_credentials(image_run):
    result, runner = image_run
    for spec in runner.specs:
        assert spec.env == {"RSI_NOTE": "x"}
        assert KEY not in " ".join(docker_argv(spec))
    assert observed(result, 1)["credential_names"] == []
    assert result["image"]["env_names"] == ["RSI_NOTE"] and result["image"]["env_dropped"] == ["LEAK", "X_TOKEN"]
    assert KEY not in json.dumps(result)


def test_cgroup_readings_become_round_resources(image_run):
    result, _ = image_run
    for entry in result["entries"]:
        assert entry["cpu_train_s"] == 4.5
        assert entry["container"]["memory_peak_mib"] == 123.0 and entry["container"]["exit_code"] == 0
    res = result["resources"]
    assert res["container_cpu_s"] == 9.0 and res["container_memory_peak_mib"] == 123.0 and res["cpu_train_s"] == 9.0
    assert [r["round"] for r in res["container_rounds"]] == [1, 2]


def test_image_run_keeps_the_run_schema(image_run):
    result, _ = image_run
    saved = json.loads((Path(result["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert RUN_KEYS <= set(saved) and saved["image"]["tag"] == "fake:image" and saved["model_name"] == "fake-model"
    assert all(ENTRY_KEYS <= set(e) for e in saved["entries"])
    assert saved["image"]["sandbox"] == ["--cpus=2", "--memory=4g", "--network=none"]
    assert saved["image"]["entry"] == ["python3", "/app/harness.py", "train"]
    assert score(saved, saved, saved)["stream"] == saved["stream"]
    assert harness_stats(saved)["rounds_with_record"] == 2


def test_upload_carries_image_config_and_record_texts(image_run, tmp_path, monkeypatch):
    result, _ = image_run
    name, config, steps = up.build_payload(result)
    assert name.endswith("__image_fake_image") and config["image"]["image_id"] == META["image_id"]
    assert "run_dir" not in str(config) and config["model_name"] == "fake-model"
    assert steps[0][0]["memory_peak_mib"] == 123.0 and steps[0][0]["container_cpu_s"] == 4.5
    texts = up.build_records(result)
    assert len(texts) == 2 and "hypothesis: Copy the parent." in texts[0]
    assert "selection reason: Fake container round 1." in texts[0] and "notes cited: n1" in texts[0]
    assert "history cited: none" in texts[0] and "model calls: 1 (" in texts[0]
    logged = []

    class Run:
        def log(self, data, step):
            logged.append((step, data))

    settings = type("Settings", (), {"Probe": staticmethod(lambda **k: k), "Terminal": staticmethod(lambda **k: k),
                                     "Core": staticmethod(lambda **k: k), "__new__": lambda cls, **k: k})
    fake = types.SimpleNamespace(Settings=settings, init=lambda **k: Run(), finish=lambda: None, Text=lambda t: t)
    monkeypatch.setitem(sys.modules, "swanlab", fake)
    up.publish(result, None, mode="offline", project="proj", public=False, log_dir=tmp_path, records=True)
    assert [data["record"] for _, data in logged] == texts
    up.publish(result, None, mode="offline", project="proj", public=False, log_dir=tmp_path)
    assert "record" not in logged[-1][1]


def test_record_texts_pass_the_privacy_scan_or_refuse(image_run, monkeypatch):
    result, _ = image_run
    leaked = json.loads(json.dumps(result))
    leaked["entries"][0]["record"]["reason"] = "kept, see C:\\work\\x.json"
    with pytest.raises(ValueError):
        up.build_records(leaked)
    monkeypatch.setenv("PYTRIO_API_KEY", KEY)
    leaked["entries"][0]["record"]["reason"] = "reply quoted " + KEY
    with pytest.raises(ValueError):
        up.build_records(leaked)
    with pytest.raises(ValueError):
        up.require_public({"hypothesis": KEY})


def test_history_ids_reach_the_record_text(image_run):
    result, _ = image_run
    second = result["entries"][1]
    assert second["record"]["history_ids"] == [result["entries"][0]["id"]]
    assert f"history cited: {result['entries'][0]['id']}" in up.record_text(second)


def test_default_path_adds_no_image_fields(twin_stream, tmp_path):
    result = run("rsi.validation.static_harness", twin_stream, "mock", rounds=1, run_dir=tmp_path / "plain")
    assert set(result) == RUN_KEYS and set(result["entries"][0]) == ENTRY_KEYS
    assert set(result["resources"]) == {"cpu_train_s", "cpu_predict_public_s", "cpu_hidden_s", "model_calls",
                                        "prompt_tokens", "completion_tokens", "wall_s"}


# ------------------------------------------------------------------ pieces without a simulation

def test_env_scrubbing():
    allowed, dropped = container_env({"PYTRIO_API_KEY": "k", "MY_TOKEN": "t", "client_secret": "s", "RSI_THRESHOLDS": "x",
                                      "HINT": "has " + KEY}, secrets=[KEY])
    assert allowed == {"RSI_THRESHOLDS": "x"} and dropped == ["HINT", "MY_TOKEN", "PYTRIO_API_KEY", "client_secret"]
    assert forbidden_name("my_Token") and forbidden_name("GPG_KEY") and not forbidden_name("RSI_THRESHOLDS")
    assert client_env({"PYTRIO_API_KEY": "k", "PATH": "p", "SWANLAB_API_KEY": "s", "GITHUB_TOKEN": "t"}) == {"PATH": "p"}


def test_docker_argv_has_the_platform_limits(tmp_path):
    executor = ImageExecutor("fake:image", metadata=META, runner=FakeRunner(), env={"RSI_NOTE": "1"})
    folder = tmp_path / "stage_02"
    stage = {"train": str(folder / "train.jsonl"), "validation": str(folder / "validation.jsonl"),
             "hidden_path": str(folder / "hidden_new.jsonl")}
    sim = types.SimpleNamespace(stream={"dataset_key": "B", "stages": [stage, stage]}, state_dir=tmp_path / "state")
    spec = executor.spec(sim, 5, 2, tmp_path / "parent", tmp_path / "work")
    argv = docker_argv(spec)
    assert argv[:4] == ["docker", "run", "--rm", "-i"] and {"--cpus=2", "--memory=4g", "--network=none"} <= set(argv)
    assert "--user" not in argv and argv[argv.index("--entrypoint") + 1:argv.index("--entrypoint") + 4] == ["sh", META["image_id"], "-c"]
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "--mount"]
    assert mounts[0].endswith("target=/previous,readonly") and mounts[3].endswith("target=/workspace")
    assert any(m.endswith("target=/state,readonly") for m in mounts) and len(mounts) == 5
    assert {str(m.source) for m in spec.mounts if m.target.startswith("/data/")} == {
        str((folder / "train.jsonl").resolve()), str((folder / "validation.jsonl").resolve())}
    assert all("hidden_new" not in m for m in mounts)      # the stage folder's hidden rows are never mounted
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "-e"] == ["RSI_NOTE=1"]
    assert argv[-1].startswith("python3 /app/harness.py train; code=$?;") and MARKER in argv[-1]
    with pytest.raises(ContainerError):
        ImageExecutor("fake:image", metadata=dict(META, user="root"), runner=FakeRunner())
    with pytest.raises(ContainerError):
        ImageExecutor("fake:image", metadata=dict(META, user=""), runner=FakeRunner())


def test_cgroup_line_and_frame_rewrite():
    assert parse_cgroup(f"log\n{MARKER} 1048576 2500000\n") == {"memory_peak_mib": 1.0, "cpu_s": 2.5}
    assert parse_cgroup(f"{MARKER} -1 \n") == {"memory_peak_mib": None, "cpu_s": None}
    assert parse_cgroup("no line") == {"memory_peak_mib": None, "cpu_s": None}
    frame = {"task_contract": {"public_projection": {"train_path": "D:\\s\\train.jsonl", "validation_path": "D:\\s\\v.jsonl"}},
             "state_path": "D:\\store\\state", "round_index": 2}
    inside = container_frame(frame, state=True)
    assert inside["task_contract"]["public_projection"] == {"train_path": "/data/train.jsonl",
                                                            "validation_path": "/data/validation.jsonl"}
    assert inside["state_path"] == "/state" and frame["state_path"] == "D:\\store\\state"
    assert container_frame(frame, state=False)["state_path"] is None


def test_wall_clock_limit_removes_the_container(twin_stream, tmp_path):
    runner = FakeRunner(mode="silent")
    executor = ImageExecutor("fake:image", metadata=META, runner=runner)
    result = run("rsi.validation.dummy_harness", twin_stream, MockLLM(), rounds=1, run_dir=tmp_path / "slow",
                 executor=executor, round_timeout_s=1.0)
    assert result["rounds_failed"] == [1] and runner.stopped == [runner.specs[0].name]
    assert "wall-clock" in result["entries"][0]["error"] and result["entries"][0]["container"]["cpu_s"] is None


def test_fatal_model_error_stops_the_container_and_the_run(twin_stream, tmp_path):
    class Fatal(RuntimeError):
        fatal = True

    def llm(messages, options):
        raise Fatal("cap reached")

    runner = FakeRunner()
    executor = ImageExecutor("fake:image", metadata=META, runner=runner)
    with pytest.raises(Fatal):
        run("rsi.validation.dummy_harness", twin_stream, llm, rounds=1, run_dir=tmp_path / "fatal", executor=executor)
    assert runner.stopped == [runner.specs[0].name]


def test_archive_info_reads_sha256_and_manifest(tmp_path):
    def make(name, config, index=None):
        path = tmp_path / name
        with tarfile.open(path, "w") as archive:
            files = {"manifest.json": [{"Config": config, "RepoTags": ["fake:image"], "Layers": []}]}
            if index:
                files["index.json"] = {"schemaVersion": 2, "manifests": [{"digest": index}]}
            for member, content in files.items():
                data = json.dumps(content).encode()
                info = tarfile.TarInfo(member)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return path
    classic = make("classic.tar", "blobs/sha256/" + "ab" * 32)
    info = archive_info(classic, META["image_id"])
    assert info["sha256"] == "sha256:" + hashlib.sha256(classic.read_bytes()).hexdigest() and info["matches_image"] is True
    assert info["file"] == "classic.tar" and info["size_bytes"] == classic.stat().st_size
    assert archive_info(make("old.tar", "cd" * 32 + ".json"), META["image_id"])["matches_image"] is False
    containerd = make("containerd.tar", "blobs/sha256/" + "cd" * 32, index=META["image_id"])   # id = index digest
    assert archive_info(containerd, META["image_id"])["matches_image"] is True


def test_cli_needs_the_key_before_any_docker_call(monkeypatch, capsys):
    monkeypatch.delenv("PYTRIO_API_KEY", raising=False)
    monkeypatch.setattr(cli, "inspect_image", lambda *a, **k: pytest.fail("docker must not be asked without a key"))
    assert cli.main(["--image", "fake:image", "--source", "twin_gas"]) == 2
    assert "PYTRIO_API_KEY" in capsys.readouterr().err


def test_cli_keeps_existing_runs_and_refuses_a_foreign_archive(monkeypatch, tmp_path):
    import rsi.validation as validation
    monkeypatch.setattr(cli, "inspect_image", lambda *a, **k: dict(META))
    monkeypatch.setattr(validation, "build_stream", lambda *a, **k: {"name": "s"})
    monkeypatch.setattr(validation, "run", lambda *a, **k: pytest.fail("an existing run directory must be kept"))
    existing = tmp_path / "existing"
    existing.mkdir()
    monkeypatch.setattr(cli, "run_directory", lambda *a: existing)
    assert cli.main(["--image", "fake:image", "--source", "twin_gas", "--mock"]) == 6
    foreign = tmp_path / "foreign.tar"
    with tarfile.open(foreign, "w") as archive:
        data = json.dumps([{"Config": "blobs/sha256/" + "cd" * 32}]).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    assert cli.main(["--image", "fake:image", "--source", "twin_gas", "--mock", "--archive", str(foreign)]) == 5
    assert cli.run_label(types.SimpleNamespace(label=None, mock=True, image="zhixun:rsi-4")) == "image_mock_zhixun_rsi-4"
