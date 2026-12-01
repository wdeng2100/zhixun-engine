"""Stage streams: split ratios, reproducibility, no leakage, sealed exclusion, official parent checkpoint."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rsi.validation import build_stream
from rsi.validation.common import ROOT, load_config, read_jsonl


def ids(path):
    return [r["id"] for r in read_jsonl(path)]


def digests(stream):
    out = Path(stream["dir"])
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*.jsonl"))}


def test_split_is_reproducible_and_seeded(tmp_path):
    a = build_stream("twin_gas", root=tmp_path / "a", train_parent_model=False)
    b = build_stream("twin_gas", root=tmp_path / "b", train_parent_model=False)
    c = build_stream("twin_gas", seed=7, root=tmp_path / "c", train_parent_model=False)
    assert digests(a) == digests(b)
    assert a["files"] == b["files"]
    assert digests(a) != digests(c)


def test_arrival_ratio_and_cumulative_public_files(tmp_path):
    stream = build_stream("twin_gas", root=tmp_path, train_parent_model=False)
    ratio = load_config()["arrival_ratio"]
    previous_train, previous_val = set(), set()
    for stage in stream["stages"]:
        train, val = ids(stage["train"]), ids(stage["validation"])
        assert previous_train <= set(train) and previous_val <= set(val)      # public files only grow
        if stage["index"] > 1:
            group = stage["new_train"] + stage["new_validation"] + stage["hidden_new"] + stage["unused"]
            assert abs(stage["new_train"] - ratio["train"] * group) <= 1
            assert abs(stage["new_validation"] - ratio["validation"] * group) <= 1
            assert abs(stage["hidden_new"] - ratio["hidden"] * group) <= 1
            assert len(train) == len(previous_train) + stage["new_train"]
        previous_train, previous_val = set(train), set(val)


def test_no_row_in_two_roles_and_hidden_not_public(tmp_path):
    stream = build_stream("twin_gas", root=tmp_path, train_parent_model=False)
    last = stream["stages"][-1]
    train, val = set(ids(last["train"])), set(ids(last["validation"]))
    hidden = [i for s in stream["stages"][1:] for i in ids(s["hidden_path"])]
    assert not (train & val)
    assert not (set(hidden) & (train | val))
    assert len(hidden) == len(set(hidden))
    assert set(ids(stream["final_hidden"])) == set(hidden)
    for stage in stream["stages"]:                       # public rows never carry metadata or origin fields
        for row in read_jsonl(stage["train"]):
            assert set(row) == {"id", "inputs", "answer"}
            break


def test_validation_origin_table_matches_stage_growth(tmp_path):
    stream = build_stream("twin_gas", root=tmp_path, train_parent_model=False)
    origin = json.loads(Path(stream["validation_origin"]).read_text(encoding="utf-8"))
    for stage in stream["stages"]:
        rows = ids(stage["validation"])
        assert sum(1 for i in rows if origin[i] == stage["index"]) == stage["new_validation"]
        assert all(origin[i] <= stage["index"] for i in rows)


def test_sealed_rows_are_excluded_and_refused(tmp_path):
    sealed = json.loads((ROOT / "configs/rsi/sealed.json").read_text(encoding="utf-8"))
    assert sealed["status"] == "approved"
    for source, item in sealed["items"].items():
        if source in ("twin_gas", "gas_turbine"):
            stream = build_stream(source, root=tmp_path / source, train_parent_model=False)
            pattern = re.compile(item["id_regex"])
            for stage in stream["stages"]:
                assert not any(pattern.search(i) for i in ids(stage["train"]) + ids(stage["validation"]))
            assert not any(pattern.search(i) for i in ids(stream["final_hidden"]))
            assert stream["sealed"]["excluded"] is True
    with pytest.raises(PermissionError):
        build_stream("twin_gas", split="sealed", root=tmp_path / "y", train_parent_model=False)


def test_sealed_year_file_is_never_opened(tmp_path, monkeypatch):
    opened = []
    real_open = Path.open

    def spy(self, *args, **kwargs):
        opened.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    stream = build_stream("gas_turbine", root=tmp_path, train_parent_model=False)
    assert "gt_2015.csv" not in opened and stream["sealed"]["files_skipped"] == ["gt_2015.csv"]


def test_official_b_split_by_device_rotation(tmp_path):
    stream = build_stream("official_B", root=tmp_path, train_parent_model=False)
    config = load_config()["sources"]["official_B"]["splits"]["default"]
    assert [s["index"] for s in stream["stages"]] == [1, 2, 3]
    assert stream["hidden_only_rows"] > 0
    first = ids(stream["stages"][0]["train"]) + ids(stream["stages"][0]["validation"])
    for entry in config["arrivals"]:
        device = entry["select"]["groups"][0]
        assert not any(f"_{device}_" in i for i in first)       # arrival devices are absent from the initial data
    final_hidden = ids(stream["final_hidden"])
    hidden_only = config["arrivals"][-1]["select"]["groups"][0]
    assert any(f"_{hidden_only}_" in i for i in final_hidden)
    assert not any(f"_{hidden_only}_" in i for s in stream["stages"] for i in ids(s["train"]))
    sealed = json.loads((ROOT / "configs/rsi/sealed.json").read_text(encoding="utf-8"))["items"]["official_B"]
    assert not any(re.search(sealed["id_regex"], i) for i in first + final_hidden)


def test_official_a_chunks_are_disjoint_and_mixed(tmp_path):
    stream = build_stream("official_A", root=tmp_path, train_parent_model=False)
    assert len(stream["stages"]) == 8
    train_ids = set(ids(stream["stages"][0]["train"]))
    assert all("_b01_" in i for i in train_ids)                           # first batch only
    released = [i for s in stream["stages"][1:] for i in ids(s["hidden_path"])]
    assert len(released) == len(set(released))
    assert not (set(released) & set(ids(stream["stages"][-1]["validation"])))


def test_parent_checkpoint_loads_with_the_official_model_class(tmp_path):
    stream = build_stream("twin_gas", root=tmp_path)
    parent = Path(stream["parent_dir"])
    assert {p.name for p in parent.iterdir()} == {"checkpoint.npz", "training.json", "history.jsonl"}
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]);"
            "from baselines.model import Model;"
            "m = Model.load(sys.argv[2]);"
            "print(json.dumps({'steps': m.meta['steps'], 'task': m.meta['task'], 'classes': m.meta['classes'],"
            "'params': m.meta['parameter_count']}))")
    out = subprocess.run([sys.executable, "-c", code, str(ROOT / stream["baselines_root"]), str(parent / "checkpoint.npz")],
                         capture_output=True, text=True, check=True)
    meta = json.loads(out.stdout)
    report = json.loads((parent / "training.json").read_text(encoding="utf-8"))
    assert meta["steps"] == report["final_steps"] > 0
    assert meta["classes"] == sorted(meta["classes"]) and len(meta["classes"]) >= 2
    assert report["train_rows"] == stream["stages"][0]["train_rows"]
    assert report["validation_rows"] == stream["stages"][0]["validation_rows"]


def test_no_names_hard_coded_in_validation_code():
    forbidden = ["Bearing", "FD00", "fd00", "Ethanol", "Acetaldehyde", "NOX", "gas_b", "xjtu", "Twin"]
    files = list((ROOT / "rsi/validation").glob("*.py")) + list((ROOT / "scripts").glob("rsi_*.py"))
    for path in files:
        text = path.read_text(encoding="utf-8")
        for word in forbidden:
            assert word not in text, f"{word} found in {path.name}"


def test_build_and_train_parent_from_another_working_directory(tmp_path, monkeypatch):
    """Relative roots and a foreign cwd must not break the parent training subprocess."""
    work = tmp_path / "elsewhere"
    work.mkdir()
    monkeypatch.chdir(work)
    stream = build_stream("twin_gas", root="rel_streams")
    assert Path(stream["dir"]).is_absolute() and Path(stream["profile"]).is_absolute()
    assert all(Path(s["train"]).is_absolute() for s in stream["stages"])
    assert (Path(stream["parent_dir"]) / "checkpoint.npz").is_file()
    from rsi.validation.streams import train_parent
    stale = json.loads((Path(stream["dir"]) / "stream.json").read_text(encoding="utf-8"))
    stale["profile"] = "rel_streams/" + Path(stale["dir"]).name + "/profile.json"      # a legacy relative record
    stale["dir"] = "rel_streams/" + Path(stale["dir"]).name
    assert train_parent(stale, force=True).is_dir()


def test_official_a_drift_split_has_cross_batch_drift(tmp_path):
    """Initial data come only from the first batch, every arrival from the second batch."""
    stream = build_stream("official_A", "drift", root=tmp_path, train_parent_model=False)
    first = stream["stages"][0]
    assert all("_b01_" in i for i in ids(first["train"]) + ids(first["validation"]))
    later = {i for s in stream["stages"][1:] for i in ids(s["hidden_path"])}
    assert later and all("_b02_" in i for i in later)
    origin = json.loads(Path(stream["validation_origin"]).read_text(encoding="utf-8"))
    last = stream["stages"][-1]
    new_rows = [i for i in ids(last["validation"]) if origin[i] > 1]
    assert new_rows and all("_b02_" in i for i in new_rows)
    assert len(stream["stages"]) == 8
