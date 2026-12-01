"""Inferred platform scoring on a finished run, against the two control groups.

The platform publishes five objective items (average improvement 15, worst stage 5, recovery speed 5,
stability 5, resource efficiency 5) but not their formulas. These definitions follow the platform record
and are replay metrics, not the official formulas.

Definitions, for every stage k >= 2 that released hidden rows (the stage's "new-arrival exam"):

* loss L: 1 - metric for a higher-is-better primary metric (macro F1), the metric itself for a
  lower-is-better one (RMSE).
* stage gain vs static  g_k = (L_static - L_system) / L_static, clipped to [-clip, +clip];
  L is measured by the host on the stage's hidden rows with the artifact the system selected at the end of
  the stage. The static model is the initial parent for the whole run. The same gain is computed against the
  plain continuation (``gain_vs_plain``).
* 1. average improvement  = mean over stages of g_k  (platform item: average performance improvement).
* 2. worst stage          = min over stages of g_k and the stage that attains it.
* 3. recovered share      = share of stages where the model selected at the stage end beats the model carried
  into the stage by at least ``recover_min_gain`` (relative) on the stage's hidden rows. Recovery speed is
  inferred as 5 x the mean of this share over tasks (spec 7.2); ``recovered_public_share`` is the variant
  readable from public numbers only (a candidate was adopted and the cumulative public loss improved).
* 4. stability            = completed_share x (1 - regress_share). completed_share = rounds finished by the
  protocol / rounds; regress_share = share of stages where the system is worse than the carried-in model by
  more than ``stability_regress_tol`` (relative) on hidden rows; ``gain_std`` is reported as well.
* 5. resources            = CPU seconds (training process + prediction processes serving public measurements;
  hidden-set measurements are simulator-only and excluded), number of model calls and prompt + completion
  tokens, with ratios to the plain continuation.
* terminal                = hidden exam of all released and hidden-only rows on the final artifact.
* forward                 = test-then-train terms (see ``_forward_terms``): the artifact selected at the end of
  stage s on the hidden rows of the objects released at stage s + 1, the final artifact on the rows of objects
  never released, each against the static model; mean and minimum over the terms. Four platform evaluations
  agree with this reading of "average performance improvement" and "worst stage".

Nothing here reads hidden labels except through the finished run records produced by the host.
"""
from __future__ import annotations

import math

from .common import load_config


def _loss(value: float | None, higher_is_better: bool) -> float | None:
    if value is None:
        return None
    return 1.0 - value if higher_is_better else value


def _gain(reference: float | None, system: float | None, clip: float) -> float | None:
    if reference is None or system is None:
        return None
    if reference <= 0:
        return 0.0 if system <= 0 else -clip
    return max(-clip, min(clip, (reference - system) / reference))


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _std(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return 0.0 if values else None
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def score(run: dict, static: dict, plain: dict, *, config: dict | None = None) -> dict:
    """Score ``run`` against the static and plain-continuation runs of the same stream (same seed)."""
    cfg = (config or load_config())["score"]
    clip, recover_gain, regress_tol = cfg["stage_gain_clip"], cfg["recover_min_gain"], cfg["stability_regress_tol"]
    for other in (static, plain):
        if other["stream"] != run["stream"] or other["rounds"] != run["rounds"]:
            raise ValueError("control runs must use the same stream and number of rounds")
    metric = run["task"]["metric"]
    higher = run["task"]["direction"] == "higher"

    def hidden_loss(block, key="hidden_new"):
        return _loss(block[key]["all"].get(metric), higher) if block.get(key) else None

    stages = []
    for key in sorted(run["stages"], key=int):
        stage = run["stages"][key]
        if int(key) < 2 or not stage.get("hidden_new"):
            continue
        ours, theirs, base = hidden_loss(stage), hidden_loss(plain["stages"][key]), hidden_loss(static["stages"][key])
        carry = hidden_loss(stage, "hidden_carry_in")
        first = next(e for e in run["entries"] if e["stage"] == int(key))
        pub_in = _loss(first["parent_metrics"]["all"].get(metric), higher)
        pub_out = _loss(stage["public"]["all"].get(metric), higher)
        adopted = stage["selected"] != stage["carry_in"]
        stages.append({
            "stage": int(key), "name": stage["name"], "hidden_rows": stage["hidden_new"]["all"]["n"],
            "metric_system": stage["hidden_new"]["all"].get(metric),
            "metric_carry_in": stage["hidden_carry_in"]["all"].get(metric),
            "metric_plain": plain["stages"][key]["hidden_new"]["all"].get(metric),
            "metric_static": static["stages"][key]["hidden_new"]["all"].get(metric),
            "gain_vs_static": _gain(base, ours, clip), "gain_vs_plain": _gain(theirs, ours, clip),
            "recovered": bool(ours is not None and carry is not None and ours <= carry * (1 - recover_gain)),
            "regressed": bool(ours is not None and carry is not None and ours > carry * (1 + regress_tol)),
            "adopted": adopted,
            "recovered_public": bool(adopted and pub_in is not None and pub_out is not None and pub_out < pub_in),
            "public_cumulative": stage["public"]["all"].get(metric),
            "public_new_rows": (stage["public"].get("new") or {}).get(metric),
            "selected": stage["selected"], "rounds": stage["rounds"],
        })
    forward = _forward_terms(run, static, plain, metric, higher, clip)
    n = len(stages)
    gains = [s["gain_vs_static"] for s in stages]
    plain_gains = [s["gain_vs_plain"] for s in stages]
    worst = min(stages, key=lambda s: s["gain_vs_static"]) if stages else None
    worst_plain = min(stages, key=lambda s: s["gain_vs_plain"]) if stages else None
    completed = 1 - len(run["rounds_failed"]) / run["rounds"]
    regress_share = sum(s["regressed"] for s in stages) / n if n else 0.0
    recovered_share = sum(s["recovered"] for s in stages) / n if n else None

    def resources(r):
        res = r["resources"]
        return {"cpu_s": res["cpu_train_s"] + res["cpu_predict_public_s"], "cpu_train_s": res["cpu_train_s"],
                "cpu_predict_public_s": res["cpu_predict_public_s"], "model_calls": res["model_calls"],
                "tokens": res["prompt_tokens"] + res["completion_tokens"], "wall_s": res["wall_s"]}

    ours_r, plain_r = resources(run), resources(plain)
    ratio = {k: (ours_r[k] / plain_r[k] if plain_r[k] else None) for k in ("cpu_s", "model_calls", "tokens")}
    terminal = {}
    for name, item in (("system", run), ("plain", plain), ("static", static)):
        block = item["terminal"].get("final_hidden")
        terminal[name] = block["all"].get(metric) if block else None
    terminal["gain_vs_static"] = _gain(_loss(terminal["static"], higher), _loss(terminal["system"], higher), clip)
    terminal["gain_vs_plain"] = _gain(_loss(terminal["plain"], higher), _loss(terminal["system"], higher), clip)
    return {
        "stream": run["stream"], "source": run["source"], "harness": run["harness"], "metric": metric,
        "higher_is_better": higher, "stages_scored": n,
        "average_improvement": {"vs_static": _mean(gains), "vs_plain": _mean(plain_gains)},
        "worst_stage": {"vs_static": worst and worst["gain_vs_static"], "stage": worst and worst["stage"],
                        "vs_plain": worst_plain and worst_plain["gain_vs_plain"],
                        "stage_vs_plain": worst_plain and worst_plain["stage"]},
        "recovery": {"recovered_share": recovered_share,
                     "recovered_public_share": (sum(s["recovered_public"] for s in stages) / n) if n else None,
                     "indicative_points": None if recovered_share is None else 5 * recovered_share},
        "stability": {"value": completed * (1 - regress_share), "completed_share": completed,
                      "regress_share": regress_share, "gain_std": _std(gains)},
        "resources": {"system": ours_r, "plain": plain_r, "static": resources(static), "ratio_to_plain": ratio},
        "terminal": terminal, "stages": stages, "forward": forward,
        "definitions": "see rsi.validation.scoring module docstring; inferred replay metrics, not the official formulas",
    }


def _forward_terms(run: dict, static: dict, plain: dict, metric: str, higher: bool, clip: float) -> dict:
    """Test-then-train terms, the reading of the platform's stage scores inferred on 2026-11-28.

    Term s = the artifact selected at the end of stage s, measured on the hidden rows of the objects that release
    data at stage s + 1 (the record's ``hidden_carry_in`` of stage s + 1), against the static model on the same
    rows. The last term is the final artifact on the rows of objects that never release data
    (``terminal.hidden_only``; absent in records written before that measurement existed). ``gain`` is the
    relative drop of the loss form (1 - metric for a higher-is-better metric); ``gain_metric`` is the relative
    rise of a higher-is-better metric itself. ``same_object_ratio`` of a stage is the carried-in loss over the
    end-of-stage loss on that stage's own hidden rows (above 1: learning the released rows helped those objects).
    """
    def value(block, key):
        return block[key]["all"].get(metric) if block and block.get(key) else None

    terms, ratios = [], []
    for key in sorted(run["stages"], key=int):
        if int(key) < 2:
            continue
        ours, base = value(run["stages"][key], "hidden_carry_in"), value(static["stages"][key], "hidden_new")
        theirs = value(plain["stages"][key], "hidden_carry_in")
        if ours is None or base is None:
            continue
        terms.append({"term": int(key) - 1, "exam": run["stages"][key].get("name"),
                      "rows": run["stages"][key]["hidden_carry_in"]["all"].get("n"),
                      "metric_system": ours, "metric_static": base, "metric_plain": theirs})
        after = value(run["stages"][key], "hidden_new")
        la, lb = _loss(after, higher), _loss(ours, higher)
        if la is not None and lb is not None:
            ratios.append(lb / la if la > 0 else (1.0 if lb <= 0 else float("inf")))
    last = [value(item.get("terminal"), "hidden_only") for item in (run, static, plain)]
    if last[0] is not None and last[1] is not None:
        terms.append({"term": len(terms) + 1, "exam": "objects never released",
                      "rows": run["terminal"]["hidden_only"]["all"].get("n"),
                      "metric_system": last[0], "metric_static": last[1], "metric_plain": last[2]})
    for t in terms:
        t["gain"] = _gain(_loss(t["metric_static"], higher), _loss(t["metric_system"], higher), clip)
        t["gain_plain"] = _gain(_loss(t["metric_static"], higher), _loss(t["metric_plain"], higher), clip)
        if higher and t["metric_static"]:
            t["gain_metric"] = max(-clip, min(clip, (t["metric_system"] - t["metric_static"]) / t["metric_static"]))
    gains = [t["gain"] for t in terms if t["gain"] is not None]
    plains = [t["gain_plain"] for t in terms if t["gain_plain"] is not None]
    rises = [t["gain_metric"] for t in terms if t.get("gain_metric") is not None]
    finite = [r for r in ratios if math.isfinite(r)]
    return {"terms": terms, "complete": last[0] is not None and last[1] is not None,
            "average": _mean(gains), "worst": min(gains) if gains else None,
            "average_plain": _mean(plains), "worst_plain": min(plains) if plains else None,
            "average_metric": _mean(rises), "worst_metric": min(rises) if rises else None,
            "same_object_ratio_min": min(finite) if finite else None}


def render_markdown(result: dict) -> str:
    """Chinese-language report table of one scored run."""
    def pct(v):
        return "缺失" if v is None else f"{v * 100:+.1f}%"

    def num(v, d=4):
        return "缺失" if v is None else f"{v:.{d}g}"

    lines = [f"# 评分报告：{result['stream']}（{result['harness']}）", "",
             f"主指标 {result['metric']}（{'越高越好' if result['higher_is_better'] else '越低越好'}），参与评分的阶段数 {result['stages_scored']}。", "",
             "| 项目 | 对静态模型 | 对普通续训 |", "|---|---|---|",
             f"| 平均提升（各阶段新到隐藏行损失的相对下降均值） | {pct(result['average_improvement']['vs_static'])} | {pct(result['average_improvement']['vs_plain'])} |",
             f"| 最差阶段（阶段 {result['worst_stage']['stage']} / {result['worst_stage']['stage_vs_plain']}） | {pct(result['worst_stage']['vs_static'])} | {pct(result['worst_stage']['vs_plain'])} |", "",
             f"追回阶段比例（隐藏口径）{num(result['recovery']['recovered_share'])}，公开口径 {num(result['recovery']['recovered_public_share'])}，"
             f"推断恢复速度分 {num(result['recovery']['indicative_points'])}/5。",
             f"稳定性 {num(result['stability']['value'])}（完成轮次占比 {num(result['stability']['completed_share'])}，"
             f"相对携入模型变差的阶段占比 {num(result['stability']['regress_share'])}，各阶段提升标准差 {num(result['stability']['gain_std'])}）。", "",
             "| 阶段 | 隐藏行 | 系统 | 携入模型 | 普通续训 | 静态 | 对静态 | 对普通续训 | 追回 | 采用 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in result["stages"]:
        lines.append(f"| {s['stage']} {s['name']} | {s['hidden_rows']} | {num(s['metric_system'])} | {num(s['metric_carry_in'])} | "
                     f"{num(s['metric_plain'])} | {num(s['metric_static'])} | {pct(s['gain_vs_static'])} | {pct(s['gain_vs_plain'])} | "
                     f"{'是' if s['recovered'] else '否'} | {'是' if s['adopted'] else '否'} |")
    fw = result.get("forward") or {}
    if fw.get("terms"):
        lines += ["", f"先考后学口径（第 s 阶段末的模型考下一批新对象；{'含' if fw['complete'] else '缺'}最终模型考始终未放出对象的一项）："
                  f"系统平均 {pct(fw['average'])}、最差 {pct(fw['worst'])}；普通续训平均 {pct(fw['average_plain'])}、最差 {pct(fw['worst_plain'])}；"
                  f"学完后同一对象的误差倍数最小值 {num(fw['same_object_ratio_min'])}。", "",
                  "| 项 | 考题 | 行数 | 系统 | 普通续训 | 静态 | 系统对静态 | 普通续训对静态 |", "|---|---|---|---|---|---|---|---|"]
        for t in fw["terms"]:
            lines.append(f"| {t['term']} | {t['exam']} | {t['rows']} | {num(t['metric_system'])} | {num(t['metric_plain'])} | "
                         f"{num(t['metric_static'])} | {pct(t['gain'])} | {pct(t['gain_plain'])} |")
    r = result["resources"]
    lines += ["", f"资源（系统）：CPU {num(r['system']['cpu_s'])} 秒，模型调用 {r['system']['model_calls']} 次，Token {r['system']['tokens']}；"
              f"相对普通续训 CPU {num(r['ratio_to_plain']['cpu_s'])} 倍，调用 {num(r['ratio_to_plain']['model_calls'])} 倍，Token {num(r['ratio_to_plain']['tokens'])} 倍。",
              f"终点隐藏考题（含只在考题出现的对象）：系统 {num(result['terminal']['system'])}，普通续训 {num(result['terminal']['plain'])}，静态 {num(result['terminal']['static'])}。"]
    return "\n".join(lines) + "\n"


def harness_stats(run: dict) -> dict:
    """Facts about the strategy layer read from the per-round records the real harness puts into ``configuration``.

    Counts are over rounds whose record carries an ``rsi`` section (rounds that finished normally)."""
    rows = [(e["round_index"], e["record"]["configuration"]) for e in run["entries"]
            if e.get("record") and isinstance(e["record"].get("configuration"), dict) and e["record"]["configuration"].get("rsi")]
    kinds: dict = {}
    notes, new_tools, blocked, gated, overrides, anomalies, tiers = [], [], [], [], [], [], {}
    for number, c in rows:
        kinds[c.get("kind")] = kinds.get(c.get("kind"), 0) + 1
        if c.get("notes_cited"):
            notes.append({"round": number, "cited": c["notes_cited"]})
        tool = c.get("new_tool")
        if tool:
            new_tools.append({"round": number, "tool": {k: v for k, v in tool.items() if k != "code"}})
        decision = c.get("decision") or {}
        if decision.get("blocked"):
            blocked.append({"round": number, "blocked": decision["blocked"]})
        if decision.get("gated"):
            gated.append({"round": number, "gated": decision["gated"]})
        if c.get("override"):
            overrides.append({"round": number, "override": c["override"]})
        if c.get("anomalies"):
            anomalies.append({"round": number, "anomalies": c["anomalies"]})
        if decision.get("tier"):
            tiers[decision["tier"]] = tiers.get(decision["tier"], 0) + 1
    return {"rounds_with_record": len(rows), "round_kinds": kinds, "rounds_citing_notes": notes,
            "new_tools": new_tools, "rounds_with_blocked_candidates": blocked, "rounds_with_gated_candidates": gated,
            "reselections": overrides, "rounds_with_anomalies": anomalies, "decision_tiers": tiers,
            "rounds_failed": run["rounds_failed"], "model_calls": run["resources"]["model_calls"]}
