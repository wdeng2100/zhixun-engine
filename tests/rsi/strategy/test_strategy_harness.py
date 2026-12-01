"""Harness tests: one round in process with a fake SDK round (real core and toolbox on a small slice of
official B), plus the full chain through the local platform simulator in new processes."""
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from rsi.harness import submission
from rsi.strategy import backend as B
from rsi.strategy.llm import MockModel, sim_model

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "data" / "raw" / "official_1_0_4" / "B"
SDK = ROOT / "data" / "raw" / "official_1_0_4" / "sdk"


class SdkError(Exception):
    """Stands in for contest_harness.errors.HarnessError (an error code in ``code``)."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


class FakeParent:
    def __init__(self, folder, digest):
        self.root, self.artifact_id, self.checkpoint_sha256 = folder, "parent-art", digest
        self.descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": ["x"]}

    def path(self, relative):
        return self.root / relative


class FakeData:
    def __init__(self, train, val):
        self.train_path, self.validation_path = str(train), str(val)


class FakeRound:
    """Records SDK calls; the model is a MockModel."""

    def __init__(self, tmp, model, state_path=None, round_index=1, pack=None, task=None, step=(20, 10)):
        PACK_ = pack or PACK
        folder = tmp / "previous"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACK_ / "checkpoint.npz", folder / "checkpoint.npz")
        digest = "sha256:" + hashlib.sha256((folder / "checkpoint.npz").read_bytes()).hexdigest()
        self.parent = FakeParent(folder, digest)
        rows = (PACK_ / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        vrows = (PACK_ / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines()
        (tmp / "train.jsonl").write_text("\n".join(rows[::step[0]]) + "\n", encoding="utf-8")
        (tmp / "validation.jsonl").write_text("\n".join(vrows[::step[1]]) + "\n", encoding="utf-8")
        self.data = FakeData(tmp / "train.jsonl", tmp / "validation.jsonl")
        self.task = task or {"task": "regression", "metric": "rmse", "metric_direction": "lower"}
        self.round_index, self.max_output_tokens = round_index, 256
        self.state_path, self.artifacts, self.frame = state_path, [], {}
        self.model_fn, self.call_ids, self.history_ids = model, [], []
        self.submitted, self.saved, self.record, self._finished = [], [], None, False

    def history(self):
        self.history_ids = ["h1"]
        return [{"id": "h1"}]

    def model(self, messages, **options):
        assert options["max_tokens"] <= self.max_output_tokens
        receipt = self.model_fn(messages, **options)
        self.call_ids.append(receipt.call_id)
        return receipt

    def submit_candidate(self, directory, **kw):
        assert len(kw["hypothesis"].encode()) <= 4000 and len(kw["change_summary"].encode()) <= 4000
        assert len(json.dumps(kw["configuration"], sort_keys=True, separators=(",", ":")).encode()) <= 65536
        for name in kw["checkpoint_paths"]:
            assert (Path(directory) / name).is_file()
        from rsi.core import Predictor, evaluate, load_rows, task_info
        predictor = Predictor(directory)
        task = task_info(self.task, predictor.meta)
        metric = evaluate(predictor, load_rows(Path(self.data.validation_path), task, "validation"), task)["metric"]
        artifact = f"cand-{len(self.submitted) + 1}"
        self.submitted.append({"dir": str(directory), "artifact_id": artifact, **kw})
        return {"artifact_id": artifact, "summary": {"metrics": {task.metric: metric}}}

    def state_workspace(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True)
        if self.state_path:
            shutil.copytree(self.state_path, directory, dirs_exist_ok=True)
        return directory

    def save_state(self, directory):
        self.saved.append(str(directory))
        return "sha256:" + "0" * 64

    def finish(self, **record):
        # The SDK's own checks (contest_harness/round.py finish): at least one cited model call, all of this round.
        if not record["model_call_ids"]:
            raise SdkError("MODEL_CALL_REQUIRED")
        if not set(record["model_call_ids"]) <= set(self.call_ids):
            raise SdkError("MODEL_CALL_UNKNOWN")
        assert set(record["history_ids"]) <= set(self.history_ids)
        for key in ("hypothesis", "change_summary", "reason"):
            assert record[key].strip() and len(record[key].encode()) <= 4000
        self.record, self._finished = record, True


@pytest.fixture()
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_WORKSPACE", str(tmp_path / "workspace"))
    return tmp_path


def test_round_with_bad_json_runs_default_and_submits(work):
    model = MockModel(replies=["not json at all"])
    rnd = FakeRound(work, model)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert config["plan_source"] == "default" and config["kind"] == "experiment"
    assert "plain" in [r["name"] for r in config["results"]]
    assert rnd.record["model_call_ids"] == ["mock-call-1", "mock-call-2"]
    # Every submitted candidate declares the main file (and the extension file when it exists).
    for item in rnd.submitted:
        files = set(p.name for p in Path(item["dir"]).iterdir())
        assert "checkpoint.npz" in item["checkpoint_paths"]
        assert ("extension.npz" in files) == ("extension.npz" in item["checkpoint_paths"])
        assert set(item["checkpoint_paths"]) == files and item["checkpoint_paths"][0] == "checkpoint.npz"
        assert item["checkpoint_paths"][-2:] == ["training.json", "history.jsonl"]
    assert rnd.saved and (Path(rnd.saved[0]) / "rsi" / "notebook.json").is_file()


def test_training_error_keeps_parent_with_real_call(work):
    class Broken:
        def __getattr__(self, name):
            if name == "train":
                def fail(*a, **k):
                    raise RuntimeError("boom")
                return fail
            return getattr(B._SHIM, name)
    B.use(core=Broken())
    try:
        rnd = FakeRound(work, MockModel())
        submission.train(rnd)
    finally:
        B.use()
    config = rnd.record["configuration"]
    assert rnd.record["selected_artifact_id"] == "parent-art"
    assert config["decision"]["eligible"] == [] and all("boom" in v for v in config["decision"]["disqualified"].values())
    assert rnd.record["model_call_ids"]


def test_unexpected_error_falls_back_and_still_calls_model(work, monkeypatch):
    monkeypatch.setattr(submission.RoundRun, "experiment", lambda self: (_ for _ in ()).throw(ValueError("broken")))
    rnd = FakeRound(work, MockModel())
    submission.train(rnd)
    assert rnd.record["selected_artifact_id"] == "parent-art" and rnd.record["configuration"]["kind"] == "fallback"
    assert rnd.record["model_call_ids"] == ["mock-call-1"] and "broken" in rnd.record["reason"]


def test_limits_helpers():
    text = "汉" * 3000
    assert len(submission.clip_bytes(text).encode()) <= 4000
    big = {"rsi": 1, "round": 1, "selected": "x", "results": ["y" * 70000]}
    assert len(json.dumps(submission.fit_config(big)).encode()) <= 65536


def test_change_summary_carries_what_the_heads_were_chosen_on():
    from types import SimpleNamespace
    record = {"post": "view_heads", "applied": True, "selected_by": "mean over clean, gain, trend", "pair": ["a", "b"],
              "pair_views": ["within"], "full_view": "slog", "c_full": 0.75, "share": 0.9,
              "scores": {"clean": 0.91, "gain": 0.86, "trend": 0.88}, "cpu_seconds": 1.0, "grid": 480}
    note = submission.heads_note(SimpleNamespace(history=[{"epoch": 1}, record]))
    assert note.startswith(" Heads: {") and '"scores":{"clean":0.91,"gain":0.86,"trend":0.88}' in note
    assert "cpu_seconds" not in note and "grid" not in note
    assert submission.heads_note(SimpleNamespace(history=[{"epoch": 1}])) == "" and submission.heads_note(None) == ""
    long = dict(record, families={f"pair {i}": [0.5] * 5 for i in range(200)})
    assert len(submission.heads_note(SimpleNamespace(history=[long]))) <= 1610
    # Class masks (view_heads prior_classes "vanished") come first: masked classes, then the nearest to the threshold.
    classes = {"Toluene": {"latest": 5, "n": 1244, "k": 5, "e": 206.87, "ratio": 0.0242, "state": "vanished", "factor": 0.0},
               "Ammonia": {"latest": 100, "n": 1244, "k": 100, "e": 231.7, "ratio": 0.4316, "state": "present", "factor": 1.0},
               "Acetone": {"latest": 532, "n": 1244, "k": 532, "e": 195.84, "ratio": 2.7165, "state": "present", "factor": 1.0}}
    masked = dict(long, prior={"mode": "vanished", "tau": 0.05, "expect": 20.0, "classes": classes})
    note = submission.heads_note(SimpleNamespace(history=[masked]))
    assert note.startswith(" Prior(tau 0.05, expect 20.0): masked ['Toluene']; Toluene 5/5/207 0.024 masked; Ammonia 100/100/232 0.43 present")
    assert " Heads: {" in note and len(note) <= 1610
    many = dict(classes, **{f"Gas{i}": dict(classes["Acetone"], ratio=1.0 + i) for i in range(40)})
    short = submission.prior_note({"mode": "vanished", "tau": 0.05, "expect": 20.0, "classes": many})
    assert "Toluene" in short and "Ammonia" in short and "Gas0" in short and "Gas5" not in short and len(short) <= 600
    assert submission.prior_note({"mode": "all", "factors": [1.0]}) == "" and submission.prior_note(None) == ""


def test_describe_and_predict(work):
    sys.path.insert(0, str(SDK))
    from contest_harness.cli import describe
    from contest_harness.predict import Sample, normalize_output
    out = io.StringIO()
    describe(submission, out)
    info = json.loads(out.getvalue())
    assert info["protocol"] == "contest.harness.workspace.v2" and info["tasks"] == ["classification", "regression"]
    folder = work / "model"
    folder.mkdir()
    shutil.copyfile(PACK / "checkpoint.npz", folder / "checkpoint.npz")
    row = json.loads((PACK / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines()[0])
    result = submission.predict(Sample("regression", row["inputs"]), folder)
    assert normalize_output("regression", result)["outputs"]["value"] >= 0


# ------------------------------------------------------------------ full chain (simulator, new processes)

def test_full_chain_official_b(tmp_path):
    """Round 1 plain vs a tool -> submit -> round 2 resumes it in a new process and trains again
    -> round 3 (unchanged data) keeps the parent."""
    from rsi.core import load_model
    from rsi.validation.simulator import run
    from rsi.validation.streams import build_stream
    stream = build_stream("official_B", root=tmp_path / "streams")
    # Round 2 retrains on the unchanged first-stage data: confirm_retrain true offers "retrain" there (the formal
    # thresholds use "later", which keeps the first stage to "parent"; test_formal_thresholds_confirm_round_two).
    override = tmp_path / "thresholds_override.json"
    override.write_text(json.dumps({"confirm_retrain": True}), encoding="utf-8")
    res = run("rsi.harness.submission", stream, llm=sim_model(retrain_rounds=(2,)), rounds=3,
              run_dir=tmp_path / "run", label="chain", env={"RSI_THRESHOLDS": str(override)})
    assert res["rounds_failed"] == []
    r1, r2, r3 = res["entries"]
    # Every file of every candidate is declared, the main checkpoint first (CONTEST_ARTIFACT_PATH).
    for e in res["entries"]:
        assert all(not files for files in (e.get("undeclared_files") or {}).values())             if isinstance(e.get("undeclared_files"), dict) else not e.get("undeclared_files")
        for artifact in e["candidate_artifact_ids"]:
            names = sorted(p.name for p in (Path(res["run_dir"]) / "store" / artifact).iterdir())
            assert "training.json" in names and "history.jsonl" in names
    c1 = r1["record"]["configuration"]
    # The round record shows the ranking basis: production ranks by the probe objects (the validation bearings).
    assert c1["decision"]["rank_basis"].startswith("probe objects")
    assert {"plain"} < {r["name"] for r in c1["results"]} and c1["kind"] == "experiment"
    assert r1["selected_artifact_id"] in r1["candidate_artifact_ids"]
    # Round 2: the selected artifact is the parent, restored in a new process, and training continues from it.
    assert r2["parent_artifact_id"] == r1["selected_artifact_id"]
    c2 = r2["record"]["configuration"]
    assert c2["kind"] == "experiment" and r2["record"]["history_ids"] == [r1["id"]]
    store = Path(res["run_dir"]) / "store"
    first = load_model(store / r1["selected_artifact_id"])
    for artifact in r2["candidate_artifact_ids"]:
        child = load_model(store / artifact)
        assert child.meta["rsi"]["parent"] == first.digests["checkpoint.npz"]
        assert child.meta["steps"] > first.meta["steps"]
    # Round 3: unchanged data, brief confirmation with one real call, the parent is kept.
    assert r3["selected_artifact_id"] == r3["parent_artifact_id"] and r3["record"]["configuration"]["kind"] == "confirm"
    assert len(r3["record"]["model_call_ids"]) == 1


def test_formal_thresholds_confirm_round_two(tmp_path):
    """Formal thresholds (confirm_retrain "later"): in the scenario of test_full_chain_official_b the model would
    retrain in round 2, but a first-stage confirmation round offers only "parent", so round 2 confirms."""
    from rsi.validation.simulator import run
    from rsi.validation.streams import build_stream
    # The harness process reads the formal file (the in-process thresholds of this suite are pinned by conftest).
    assert json.loads((ROOT / "configs" / "rsi" / "thresholds.json").read_text(encoding="utf-8"))["confirm_retrain"] == "later"
    stream = build_stream("official_B", root=tmp_path / "streams")
    res = run("rsi.harness.submission", stream, llm=sim_model(retrain_rounds=(2,)), rounds=2,
              run_dir=tmp_path / "run", label="formal")
    assert res["rounds_failed"] == []
    r1, r2 = res["entries"]
    c2 = r2["record"]["configuration"]
    assert r1["record"]["configuration"]["kind"] == "experiment"
    assert c2["kind"] == "confirm" and c2["options"] == ["parent"] and c2["stage"] == 0
    assert r2["selected_artifact_id"] == r2["parent_artifact_id"] == r1["selected_artifact_id"]
    assert len(r2["record"]["model_call_ids"]) == 1


def test_stage_switch_reevaluates_earlier_best(work):
    """Spec 5.2 step 9: the best artifact of an earlier stage is restored and measured as a candidate."""
    from rsi.core import load_rows, task_info, load_model
    rnd = FakeRound(work, MockModel())
    old = work / "store" / "old-art"
    old.mkdir(parents=True)
    shutil.copyfile(PACK / "checkpoint.npz", old / "checkpoint.npz")
    rnd.artifacts = [{"artifact_id": "old-art"}, {"artifact_id": "parent-art"}]
    restored = []

    def restore_artifact(artifact_id, directory):
        restored.append(artifact_id)
        shutil.copytree(work / "store" / artifact_id, directory)
        return Path(directory)
    rnd.restore_artifact = restore_artifact
    run = submission.RoundRun(rnd)
    run.work = work / "w"
    run.work.mkdir()
    parent = load_model(rnd.parent.root)
    run.task = task_info(rnd.task, parent.meta)
    run.val = load_rows(Path(rnd.data.validation_path), run.task, "validation")
    run.rounds = [{"stage": 0, "artifact_id": "old-art"}, {"stage": 1, "artifact_id": "parent-art"}]
    out = run.history_candidates()
    assert restored == ["old-art"] and out[0]["kind"] == "history" and out[0]["qualified"]
    assert out[0]["metrics"]["all"]["metric"] > 0


# ------------------------------------------------------------------ model-written tools (spec 5.5)

def weak_state(tmp):
    """A state whose log shows two experiment rounds with negligible gains (triggers a new tool)."""
    folder = tmp / "state0"
    (folder / "rsi").mkdir(parents=True)
    rounds = [{"round": i, "stage": 0, "kind": "experiment", "tools": ["plain"], "best_gain": 0.0} for i in (1, 2)]
    (folder / "rsi" / "log.json").write_text(json.dumps({"version": 1, "rounds": rounds}), encoding="utf-8")
    return folder


GOOD_CODE = ("def train_tool(parent, train, api):\n"
             "    plan = api.TrainPlan(tool='mock_tool', params={}, epochs=3, l2sp=1e-3)\n"
             "    return api.train(parent, train, plan)")


def test_new_tool_written_checked_raced_and_reused(work, monkeypatch):
    # Three submissions so the new tool reaches the platform whatever its rank among eligible candidates.
    th = dict(B.thresholds(), max_submit=3)
    monkeypatch.setattr(B, "thresholds", lambda path=None: dict(th))
    model = MockModel(code=GOOD_CODE, choose="new_mock_tool")
    rnd = FakeRound(work, model, state_path=weak_state(work), round_index=3)
    submission.train(rnd)
    config = rnd.record["configuration"]
    steps = [c["step"] for c in config["calls"]]
    assert steps == ["plan", "code", "choose"]
    assert model.requests[1]["options"] == {"max_tokens": min(900, rnd.max_output_tokens), "temperature": 0,
                                            "enable_thinking": False}
    tool = config["new_tool"]
    assert tool["name"] == "mock_tool" and tool["outcome"]["ok"] and tool["outcome"]["qualified"]
    assert "def train_tool" in tool["code"] and tool["code_sha256"].startswith("sha256:")
    assert "new_mock_tool" in [r["name"] for r in config["results"]]
    assert config["selected"] == "new_mock_tool" and tool["adopted"] and config["library"] == ["mock_tool"]
    saved = Path(rnd.saved[-1])
    book = json.loads((saved / "rsi" / "toolbook.json").read_text(encoding="utf-8"))
    assert "mock_tool" in book["tools"] and book["attempts"][0]["outcome"]["ok"]
    # Next round: the library tool is offered by name and runs isolated again.
    work2 = work / "next"
    work2.mkdir()
    model2 = MockModel(plan_tool="lib_mock_tool", retrain_rounds=(4,))
    rnd2 = FakeRound(work2, model2, state_path=saved, round_index=4)
    submission.train(rnd2)
    config2 = rnd2.record["configuration"]
    assert "lib_mock_tool" in model2.requests[0]["messages"][1]["content"] or config2["kind"] == "experiment"
    names = [r["name"] for r in config2["results"]]
    assert "lib_mock_tool" in names and config2["new_tool"] is None


def test_new_tool_illegal_code_is_rejected(work):
    bad = "import os\ndef train_tool(parent, train, api):\n    os.system('echo x')\n    return parent\n"
    rnd = FakeRound(work, MockModel(code=bad, repair_code=bad), state_path=weak_state(work), round_index=3)
    submission.train(rnd)
    tool = rnd.record["configuration"]["new_tool"]
    assert "import not allowed: os" in tool["repair"]["first_error"]     # one repair call, still unsafe
    assert not tool["outcome"]["ok"] and "static" in tool["outcome"]["error_text"]
    assert "import not allowed: os" in tool["outcome"]["checks"] and not tool["adopted"]
    assert rnd.record["configuration"]["library"] == []
    assert "new_mock_tool" in rnd.record["configuration"]["decision"]["disqualified"]


def test_new_tool_timeout_is_contained(work, monkeypatch):
    th = dict(B.thresholds(), new_tool_timeout_s=3)
    monkeypatch.setattr(B, "thresholds", lambda path=None: dict(th))
    loop = "def train_tool(parent, train, api):\n    while True:\n        pass\n"
    rnd = FakeRound(work, MockModel(code=loop, repair_code=loop), state_path=weak_state(work), round_index=3)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert "time limit" in config["new_tool"]["outcome"]["error_text"]
    assert config["kind"] == "experiment" and config["selected"] != "new_mock_tool"


def test_new_tool_cap_per_run(work):
    state = weak_state(work)
    attempts = [{"name": f"t{i}", "round": i} for i in range(2)]
    (state / "rsi" / "toolbook.json").write_text(json.dumps({"attempts": attempts, "tools": {}}), encoding="utf-8")
    rnd = FakeRound(work, MockModel(code=GOOD_CODE), state_path=state, round_index=3)
    submission.train(rnd)
    config = rnd.record["configuration"]
    assert config["new_tool"] is None and [c["step"] for c in config["calls"]] == ["plan", "choose"]
    assert any("limit" in a for a in config["anomalies"])


def test_weak_evidence_round_submits_shrunk_candidate(work, monkeypatch):
    """Rows the state does not know are this stage's new rows (40 train, 5 validation: weak evidence);
    submitted candidates are parent-candidate interpolations whose ratio the holdout picked."""
    import rsi.strategy as strategy
    from rsi.core import load_model, load_rows, task_info
    real = strategy.decide

    def passing(results, report, task, th):
        # Whatever the gates say on this tiny slice, let plain through so the shrink step runs.
        d = real(results, report, task, th)
        if not d["submit"]:
            d.update(eligible=["plain"], top="plain", submit=["plain"])
        return d
    monkeypatch.setattr(strategy, "decide", passing)
    th = dict(B.thresholds(), weak_shrink=True)  # the calibrated base switches shrinkage off
    monkeypatch.setattr(B, "thresholds", lambda path=None: dict(th))
    from rsi.strategy import mark_arrivals, write_arrivals
    rnd = FakeRound(work, MockModel(), round_index=5)
    parent = load_model(rnd.parent.root)
    task = task_info(rnd.task, parent.meta)
    train = load_rows(Path(rnd.data.train_path), task, "train")
    val = load_rows(Path(rnd.data.validation_path), task, "validation")
    known_t, known_v = np.ones(len(train.y), bool), np.ones(len(val.y), bool)
    known_t[-40:], known_v[-5:] = False, False
    _, _, info = mark_arrivals(B.subset(train, known_t), B.subset(val, known_v), None)
    state = work / "state_known"
    write_arrivals(info, state)
    rnd.state_path = str(state)
    submission.train(rnd)
    decision = rnd.record["configuration"]["decision"]
    assert decision["evidence"] == "weak" and decision["submit"]
    for name in decision["submit"]:
        shrink = decision["shrink"][name]
        assert shrink["ok"] and shrink["holdout_rows"] == 10 and shrink["new_validation_rows"] == 5
        assert shrink["alpha"] in (0.25, 0.5, 0.75, 1.0) and set(shrink["alphas"]) == {"0.25", "0.5", "0.75", "1"}
    assert rnd.record["configuration"]["thresholds"]["override"] is None


def _release_case(state="released", factors=(1.0, 1.0, 0.0), eligible=None, on=True):
    """A parent masking class 'c', two trained candidates whose view heads read `state` for it, a decision table
    that kept the parent (or picked `eligible`)."""
    import copy
    from types import SimpleNamespace
    parent = SimpleNamespace(meta={"classes": ["a", "b", "c"]},
                             extension={"spec": {"view": {"prior": True}}, "fixed": {"view_prior": np.array(factors)}})
    heads = lambda st: SimpleNamespace(history=[{"post": "view_heads", "prior": {"classes": {"c": {"state": st}}}}])  # noqa: E731
    by_name = {"parent": {"name": "parent", "kind": "parent", "error": {"new": 0.375}},
               "plain": {"name": "plain", "kind": "train", "ok": True, "qualified": True, "error": {"new": 0.125},
                         "loss": {"all": 0.03}, "trained": heads(state)},
               "view_heads": {"name": "view_heads", "kind": "train", "ok": True, "qualified": True, "error": {"new": 0.0},
                              "loss": {"all": 0.03}, "trained": heads(state)},
               "broken": {"name": "broken", "kind": "train", "ok": False, "qualified": False, "error": {"new": 0.0}}}
    decision = {"eligible": list(eligible or []), "submit": list(eligible or []), "disqualified": {"broken": "failed"},
                "gated": {"plain": "weak evidence without 5.3 support", "view_heads": "weak evidence without 5.3 support"},
                "blocked": {}}
    run = SimpleNamespace(th={"prior_release_override": on}, parent=parent, B=B)
    before = copy.deepcopy(decision)
    submission.RoundRun.release_override(run, decision, by_name)
    return before, decision


def test_release_override_takes_the_best_new_row_candidate_when_the_masking_parent_was_kept():
    _, decision = _release_case()
    over = decision["release_override"]
    assert decision["eligible"] == decision["submit"] == ["view_heads"] and decision["top"] == "view_heads"
    assert over["selected"] == "view_heads" and over["released"] == ["c"] and over["new_error"] == 0.0
    assert over["bypassed"] == {"gated": "weak evidence without 5.3 support"} and over["candidates"] == ["plain", "view_heads"]
    assert over["parent_new_error"] == 0.375 and "broken" not in over["candidates"]


def test_release_override_leaves_the_decision_alone_otherwise():
    for kwargs in ({"state": "kept"}, {"state": "present"}, {"on": False}, {"factors": (1.0, 1.0, 1.0)},
                   {"eligible": ["plain"]}):
        before, decision = _release_case(**kwargs)
        assert decision == before, kwargs


def test_confirm_retrain_limits_the_brief_round_options():
    from types import SimpleNamespace
    options = lambda th, stage, gain=0.2: submission.RoundRun.confirm_options(  # noqa: E731
        SimpleNamespace(th=dict({"weak_gain": 0.005}, **th), B=B), {"best_gain": gain}, stage)
    assert options({}, 0) == options({}, 2) == ["parent", "retrain"]                 # default: as before
    assert options({"confirm_retrain": True}, 0) == ["parent", "retrain"]
    assert options({"confirm_retrain": "later"}, 0) == ["parent"]                      # no batch has arrived yet
    assert options({"confirm_retrain": "later"}, 1) == ["parent", "retrain"]
    assert options({"confirm_retrain": False}, 0) == options({"confirm_retrain": False}, 3) == ["parent"]
    assert options({}, 1, gain=0.0) == ["parent"]                                     # below weak_gain: parent only


_CodeError = SdkError


def test_lost_host_connection_raises_the_first_error_and_a_failed_fallback_call_is_contained(work, monkeypatch):
    def boom(self):
        raise RuntimeError("training broke")
    monkeypatch.setattr(submission.RoundRun, "run", boom)
    for code in ("HOST_STREAM_CLOSED", "RPC_MISMATCH"):
        def lost(self, code=code):
            raise _CodeError(code)
        monkeypatch.setattr(submission.RoundRun, "run", lost)
        rnd = FakeRound(work / code, MockModel())
        with pytest.raises(_CodeError) as info:
            submission.train(rnd)
        assert info.value.code == code and rnd.record is None                     # no fallback attempted
    monkeypatch.setattr(submission.RoundRun, "run", boom)
    rnd = FakeRound(work / "unknown", MockModel())
    rnd._outcome_unknown = True                                                   # a request went out, no reply
    with pytest.raises(RuntimeError, match="training broke"):
        submission.train(rnd)
    assert rnd.record is None

    def model_fails(code):
        def fn(messages, **options):
            raise _CodeError(code) if code else ValueError("model down")
        return fn
    # An ordinary failure of the extra call: no model call this round, and the SDK's finish would refuse
    # (MODEL_CALL_REQUIRED); the round's first error ends it instead, logged.
    rnd = FakeRound(work / "model_down", model_fails(None))
    with pytest.raises(RuntimeError, match="training broke"):
        submission.train(rnd)
    assert rnd.record is None and rnd.call_ids == []
    rnd = FakeRound(work / "host_gone", model_fails("HOST_STREAM_CLOSED"))         # the host went away meanwhile
    with pytest.raises(RuntimeError, match="training broke") as info:
        submission.train(rnd)
    assert getattr(info.value.__cause__, "code", None) == "HOST_STREAM_CLOSED" and rnd.record is None


class _FlakyModel(MockModel):
    """MockModel whose first ``fail`` requests raise ``code`` (the receipt problem of the SDK, or a lost host)."""

    def __init__(self, fail, code="MODEL_RECEIPT_INVALID", **rules):
        super().__init__(**rules)
        self.fail, self.code, self.tries = fail, code, 0

    def __call__(self, messages, **options):
        self.tries += 1
        if self.tries <= self.fail:
            raise SdkError(self.code)
        return super().__call__(messages, **options)


def _thresholds(monkeypatch, **changes):
    real = B.thresholds
    monkeypatch.setattr(B, "thresholds", lambda *a, **k: dict(real(*a, **k), **changes))


def test_receipt_problem_is_retried_twice_after_5_and_15_seconds(work, monkeypatch, capsys):
    waits = []
    monkeypatch.setattr(submission.RoundRun, "__init__", _wrap_init(lambda run: setattr(run, "sleep", waits.append)))
    rnd = FakeRound(work / "ok", _FlakyModel(fail=2))
    submission.train(rnd)
    conf = rnd.record["configuration"]
    assert conf["kind"] == "experiment" and waits == [5.0, 15.0] and rnd.record["model_call_ids"]
    assert sum("MODEL_RECEIPT_INVALID; retry" in a for a in conf["anomalies"]) == 2
    err = capsys.readouterr().err
    assert "model_request failed" in err and "model_request returned" in err
    # Three failures in a row: the plan call gives up after two retries, the round keeps the parent (fallback),
    # whose own call is the round's real call.
    waits.clear()
    rnd = FakeRound(work / "plan_down", _FlakyModel(fail=3))
    submission.train(rnd)
    conf = rnd.record["configuration"]
    assert waits == [5.0, 15.0] and conf["kind"] == "fallback" and [c["step"] for c in conf["calls"]] == ["fallback"]
    assert conf["anomalies"][-1] == "round: SdkError: MODEL_RECEIPT_INVALID"
    # Every call fails: no real call this round, which ends with that error (the SDK would refuse to finish).
    waits.clear()
    rnd = FakeRound(work / "down", _FlakyModel(fail=99))
    with pytest.raises(SdkError) as info:
        submission.train(rnd)
    assert info.value.code == "MODEL_RECEIPT_INVALID" and rnd.record is None and rnd.call_ids == []
    # A lost host is never retried.
    waits.clear()
    rnd = FakeRound(work / "lost", _FlakyModel(fail=1, code="HOST_STREAM_CLOSED"))
    with pytest.raises(SdkError):
        submission.train(rnd)
    assert waits == []


def _wrap_init(after):
    real = submission.RoundRun.__init__

    def init(self, rnd):
        real(self, rnd)
        after(self)
    return init


def test_choose_call_false_takes_the_decision_table_first_without_a_call(work, monkeypatch, capsys):
    rnd_on = FakeRound(work / "on", MockModel())
    submission.train(rnd_on)
    _thresholds(monkeypatch, choose_call=False)
    rnd_off = FakeRound(work / "off", MockModel())
    submission.train(rnd_off)
    on, off = rnd_on.record["configuration"], rnd_off.record["configuration"]
    assert [c["step"] for c in on["calls"]] == ["plan", "choose"]
    assert [c["step"] for c in off["calls"]] == ["plan"] and off["choose_call"] is False and "choose_call" not in on
    assert rnd_off.record["model_call_ids"] == ["mock-call-1"] and len(rnd_on.record["model_call_ids"]) == 2
    assert off["selected"] == on["selected"] and off["decision"]["eligible"] == on["decision"]["eligible"]
    err = capsys.readouterr().err
    for what in ("history sent", "history returned", "model_request sent", "model_request returned",
                 "submit_candidate sent", "save_state sent", "finish sent", "finish returned"):
        assert what in err, what
    assert "step=plan" in err and "step=choose" in err
