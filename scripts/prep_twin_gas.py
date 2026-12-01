"""UCI Twin Gas Sensor Arrays（id 361）预处理：每次测量（600 秒、100 Hz、8 个传感器）提取双向特征，写成一张表。

python -I scripts/prep_twin_gas.py

只读取文本数值，不执行压缩包内任何内容。响应方向不预设（金属氧化物传感器遇还原性气体电阻下降，
遇氧化性气体可能上升），每个传感器同时取两个方向，共 9 个特征、72 维：
  base  前 5 秒均值（通气前基线）   final 最后 10 秒均值
  max   全程最大值                  min   全程最小值
  up    max − base                  down  base − min
  rmax  max / base                  rmin  min / base
  tdev  偏离基线最大的时刻（秒）
文件名 B<板>_G<气体>_F<浓度>_R<重复>.txt 解析为 board / gas / conc / rep，segment = B<板>_R<重复>。
输出 data/raw/twin_gas/features.csv（data/raw 已被 git 忽略）。
"""

import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/raw/twin_gas/extracted/data1"
OUT = ROOT / "data/raw/twin_gas/features.csv"
PAT = re.compile(r"B(\d)_G(\w+)_F(\d+)_R(\d)$")
NAMES = ("base", "final", "max", "min", "up", "down", "rmax", "rmin", "tdev")


def features(path: Path) -> list[float]:
    a = np.loadtxt(path, dtype=np.float64)
    t, s = a[:, 0], a[:, 1:]
    base = s[t < 5].mean(0)
    final = s[t >= t.max() - 10].mean(0)
    mx, mn = s.max(0), s.min(0)
    tdev = t[np.abs(s - base).argmax(0)]
    out = []
    for j in range(s.shape[1]):
        b = base[j] if base[j] else 1.0
        out += [base[j], final[j], mx[j], mn[j], mx[j] - base[j], base[j] - mn[j], mx[j] / b, mn[j] / b, tdev[j]]
    return out


def main() -> int:
    files = sorted(SRC.glob("*.txt"))
    names = [f"s{j + 1}_{k}" for j in range(8) for k in NAMES]
    rows = []
    for f in files:
        m = PAT.match(f.stem)
        if not m:
            print(f"跳过无法解析的文件名：{f.name}")
            continue
        b, g, c, r = m.groups()
        rows.append([f"B{b}_R{r}", int(b), int(r), g, int(c), *features(f)])
    rows.sort(key=lambda x: (x[1], x[2], x[3], x[4]))
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["segment", "board", "rep", "gas", "conc", *names])
        w.writerows(rows)
    print(f"写出 {len(rows)} 行 → {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
