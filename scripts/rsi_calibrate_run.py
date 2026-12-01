"""Run calibration configs over streams with at most two simulations at a time (two worker queues).

python scripts/rsi_calibrate_run.py --configs K1 K5 [--streams official_A:drift official_A:default ...] [--workers 2]

Every item is one ``rsi_validate.py trial <source> --split <split> --config <K> --harness rsi.harness.submission
--strategy-mock --reuse-controls`` call (controls are created on first use). Logs: data/raw/cal_<source>_<split>_<K>.log.
Items of the same stream never run at the same time (a worker takes whole streams).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ["official_A:drift", "official_A:default", "official_B:default", "official_B:rotation2",
           "official_C:default", "official_C:rotation2", "twin_gas:default", "gas_turbine:default"]


def run_stream(item: str, configs: list[str]) -> list[tuple[str, str, int]]:
    source, split = item.split(":")
    out = []
    for config in configs:
        log = ROOT / "data/raw" / f"cal_{source}_{split}_{config}.log"
        with log.open("w", encoding="utf-8") as handle:
            code = subprocess.run([sys.executable, str(ROOT / "scripts/rsi_validate.py"), "trial", source, "--split", split,
                                   "--config", config, "--harness", "rsi.harness.submission", "--strategy-mock",
                                   "--reuse-controls"], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT).returncode
        out.append((item, config, code))
        print(item, config, "exit", code, flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["K1", "K5"])
    parser.add_argument("--streams", nargs="+", default=DEFAULT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers > 2:
        parser.error("at most two simulations at a time")
    with ThreadPoolExecutor(args.workers) as pool:
        results = [r for part in pool.map(lambda item: run_stream(item, args.configs), args.streams) for r in part]
    return 0 if all(code == 0 for _, _, code in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
