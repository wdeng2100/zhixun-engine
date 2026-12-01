"""Replies of the real 27B (local live runs on official A and C) as fixtures for parsing."""
import json
from pathlib import Path

from rsi.strategy import Notebook
from rsi.strategy.decide import choose
from rsi.strategy.llm import MockModel, parse_code, salvage
from rsi.strategy.newtool import static_check

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "live_27b_replies.json").read_text(encoding="utf-8"))


def test_code_is_taken_from_the_fence():
    for key in ("A6", "A7", "C9"):
        reply = FIXTURES[key]["reply"]
        assert reply.startswith("# name:") and "```python" in reply
        parsed = parse_code(reply)
        assert "```" not in parsed["code"] and not parsed["code"].lstrip().startswith("#")
        assert "def train_tool(parent, train, api):" in parsed["code"]
        assert parsed["name"].startswith("regime_aware") and parsed["hypothesis"].startswith("Combining")
        # All three replies stop at the output limit: the fence is never closed.
        assert any("not closed" in p for p in parsed["problems"])
    # After removing the fence the A replies are valid Python (they fail later, at run time);
    # the C reply is cut inside a string literal.
    assert static_check(parse_code(FIXTURES["A6"]["reply"])["code"]) == []
    assert static_check(parse_code(FIXTURES["A7"]["reply"])["code"]) == []
    assert any("unterminated string" in p for p in static_check(parse_code(FIXTURES["C9"]["reply"])["code"]))


def test_fence_variants():
    body = "def train_tool(parent, train, api):\n    return api.train(parent, train, api.TrainPlan(tool='t', params={}))\n"
    for fence in ("```python\n", "```py\n", "```\n", "```Python \n".lower()):
        parsed = parse_code(f"# name: t1\n# hypothesis: h\n\n{fence}{body}```\ntrailing words")
        assert parsed["code"] == body and parsed["problems"] == [] and parsed["name"] == "t1"
    assert parse_code(body)["code"] == body                     # no fence: the whole reply
    assert parse_code("no code here")["code"] == ""


def test_cut_choice_reply_is_salvaged_within_the_options():
    reply = FIXTURES["A7_choose"]["reply"]
    assert salvage(reply, "choice") == "parent"
    decision = {"eligible": ["new_weight", "class_balance"], "tier": "mild", "evidence": "weak", "metric": "macro_f1"}
    # Platform and local values agree (rsi-4: a missing value is an anomaly, no longer "consistent").
    names = ("new_weight", "class_balance")
    platform = {"parent_artifact_id": "p", "metric": "macro_f1", "local": {n: 0.9 for n in names}, "history": {},
                "options": {}, "submitted": {n: {"artifact_id": "a-" + n, "summary": {"metrics": {"macro_f1": 0.9}}}
                                             for n in names}}
    out = choose(MockModel(replies=[reply]), decision, platform, notebook=Notebook(), calls=[])
    # The salvaged choice is "parent", which is not selectable while candidates are eligible (spec 5.2 step 8).
    assert out["salvaged"] == ["choice", "reason"] and out["options"] == ["new_weight", "class_balance"]
    assert out["selected"] == "new_weight" and out["override"]["wanted"] == "parent"
    # A salvaged choice outside the options still falls back to the top eligible candidate.
    bad = '{"choice":"history:x","reason":"cut'
    out = choose(MockModel(replies=[bad]), decision, platform, notebook=Notebook(), calls=[])
    assert out["selected"] == "new_weight" and out["override"]["wanted"] == "history:x"


def test_cut_code_reply_is_not_run(tmp_path, monkeypatch):
    """A code reply whose fence never closes is recorded as a parse failure and never executed."""
    from rsi.harness import submission
    run = submission.RoundRun(type("R", (), {"model": MockModel(replies=[FIXTURES["A6"]["reply"]]),
                                             "max_output_tokens": 512, "round_index": 6})())
    from rsi.strategy.toolbook import ToolBook
    run.toolbook, run.rounds, run.isolated = ToolBook(), [], []
    written = run.write_new_tool({"new_tool_trigger": True, "flags": [], "task": "classification", "metric": "m",
                                  "stage": 1, "rows": {}, "evidence": "weak", "tier": "mild", "parent": {}}, {})
    assert run.isolated == [] and written["outcome"]["error_text"].startswith("parse:")
    assert "not closed" in written["outcome"]["error_text"] and "```" not in written["code"]
