"""Summarize calibration runs: one row per config over the chosen streams.

python scripts/rsi_calibrate_summary.py [--streams official_A__default__20261126 ...] [--configs K0 K1 ...]

Reads data/raw/rsi_runs/<stream>/score_submission_<config>.json and stats_submission_<config>.json written by
``rsi_validate.py trial --config``. A degraded stage is one where the system's hidden loss is more than the
configured tolerance worse than the model carried into the stage. Hidden row counts of every stage are printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.validation.common import load_config, resolve  # noqa: E402

DEFAULT_STREAMS = ["official_A__default", "official_A__chunks4", "official_B__default", "official_B__rotation2",
                   "official_C__default", "official_C__rotation2"]


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


def load(stream, config, root):
    folder = root / f"{stream}__{load_config()['default_seed']}"
    path = folder / f"score_submission_{config}.json"
    if not path.is_file():
        return None
    stats = folder / f"stats_submission_{config}.json"
    return json.loads(path.read_text(encoding="utf-8")), (json.loads(stats.read_text(encoding="utf-8")) if stats.is_file() else {})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", nargs="*", default=DEFAULT_STREAMS)
    parser.add_argument("--configs", nargs="*", default=["K0", "K1", "K2", "K3", "K4"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    root = resolve(load_config()["run_root"])
    lines = ["# 阈值标定汇总", ""]
    summary_rows = []
    for config in args.configs:
        found = {s: load(s, config, root) for s in args.streams}
        missing = [s for s, v in found.items() if v is None]
        scores = [v[0] for v in found.values() if v]
        stats = [v[1] for v in found.values() if v]
        n = len(scores)
        degraded = sum(sum(1 for g in s["stages"] if g["regressed"]) for s in scores)
        stages = sum(len(s["stages"]) for s in scores)
        summary_rows.append({
            "config": config, "streams": n, "missing": missing,
            "avg_vs_static": mean(s["average_improvement"]["vs_static"] for s in scores),
            "avg_vs_plain": mean(s["average_improvement"]["vs_plain"] for s in scores),
            "worst_vs_static": min((s["worst_stage"]["vs_static"] for s in scores if s["worst_stage"]["vs_static"] is not None), default=None),
            "worst_vs_plain": min((s["worst_stage"]["vs_plain"] for s in scores if s["worst_stage"]["vs_plain"] is not None), default=None),
            "degraded_stages": degraded, "stages": stages,
            "terminal_gain_vs_static": mean(s["terminal"]["gain_vs_static"] for s in scores),
            "terminal_gain_vs_plain": mean(s["terminal"]["gain_vs_plain"] for s in scores),
            "cpu_s": sum(s["resources"]["system"]["cpu_s"] for s in scores),
            "calls": sum(s["resources"]["system"]["model_calls"] for s in scores),
            "blocked_rounds": sum(len(t.get("rounds_with_blocked_candidates", [])) for t in stats),
            "adopted_stages": sum(1 for s in scores for g in s["stages"] if g["adopted"]),
            "per_stream": {name: v[0] for name, v in found.items() if v}})
    lines += ["| 配置 | 流数 | 平均提升(静态) | 平均提升(普通续训) | 最差阶段(静态) | 最差阶段(普通续训) | 退化阶段 | 终点提升(静态) | 终点提升(普通续训) | CPU 秒 | 调用 | 采用阶段 | 缺流 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary_rows:
        lines.append(f"| {r['config']} | {r['streams']} | {fmt(r['avg_vs_static'])} | {fmt(r['avg_vs_plain'])} | {fmt(r['worst_vs_static'])} | "
                     f"{fmt(r['worst_vs_plain'])} | {r['degraded_stages']}/{r['stages']} | {fmt(r['terminal_gain_vs_static'])} | "
                     f"{fmt(r['terminal_gain_vs_plain'])} | {r['cpu_s']:.0f} | {r['calls']} | {r['adopted_stages']} | {','.join(r['missing']) or '-'} |")
    lines += ["", "## 各流各阶段（隐藏行数、对静态与对普通续训的提升、是否变差）", ""]
    for r in summary_rows:
        lines.append(f"### {r['config']}")
        for name, score in r["per_stream"].items():
            parts = [f"阶段{g['stage']}[{g['hidden_rows']}行 静{fmt(g['gain_vs_static'], 2)} 普{fmt(g['gain_vs_plain'], 2)}{' 变差' if g['regressed'] else ''}]"
                     for g in score["stages"]]
            lines.append(f"- {name}: " + " ".join(parts))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(summary_rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
