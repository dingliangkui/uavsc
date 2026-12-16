"""W8.2 补生成 W1 实测字段论文级图（feature_freq.csv → 柱状/散点）。

任务书要求论文级图表含"实测字段表"，但 W1 的实测字段统计只产出了 CSV
（feature_freq.csv），没有对应图。本脚本补一张：横轴为实测频率（对数），
纵轴为采样总数，气泡大小=净荷码率，颜色=业务类别，用于展示"哪些字段高频
高开销、哪些可降采样"。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "result" / "tables" / "feature_freq.csv"
OUT = ROOT / "result" / "figures" / "w1_field_freq.png"

COLORS = {"c": "#c0392b", "s": "#2980b9", "t": "#27ae60",
          "onboard": "#95a5a6"}
NAMES = {"c": "任务级指令", "s": "监管报送", "t": "平台健康", "onboard": "机载内部"}


def main() -> int:
    rows = []
    with open(CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "topic": r["topic"], "cls": r["类别"],
                    "freq": float(r["实测频率Hz"]),
                    "cnt": float(r["采样总数"]),
                    "dur": float(r["累计时长s"]),
                })
            except (KeyError, ValueError):
                continue
    if not rows:
        print("[skip] 无数据")
        return 0
    fig, ax = plt.subplots(figsize=(10, 6))
    for cls, color in COLORS.items():
        sub = [r for r in rows if r["cls"] == cls]
        if not sub:
            continue
        ax.scatter([r["freq"] for r in sub], [r["cnt"] for r in sub],
                   c=color, s=35, alpha=0.75,
                   label=f"{NAMES.get(cls, cls)} (n={len(sub)})")
        # 标注高频高开销的 topic
        for r in sorted(sub, key=lambda x: -x["freq"])[:3]:
            ax.annotate(r["topic"].replace("_", "\n"), (r["freq"], r["cnt"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("实测频率 (Hz, 对数)")
    ax.set_ylabel("采样总数 (对数)")
    ax.set_title("W1 实测字段频率—采样规模（颜色=业务类别，"
                 "右上=高频高开销需优先降采样）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"[ok] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
