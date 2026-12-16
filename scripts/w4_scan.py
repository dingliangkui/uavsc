"""W4.1 单变量参数扫描（每点 ≥20 次 Monte Carlo，种子公开）。

对四类失真做参数扫描：丢包 0→30%、量化 3→16 bit、时延 100→2000 ms、
语义改写幅度 0→500 m。每点跑 ≥20 次不同种子，覆盖三类业务（c/s/t）。

用法::

    python scripts/w4_scan.py                 # 1200 s / 20 MC
    python scripts/w4_scan.py --duration 600 --mc 20

产出
----
``result/tables/w4_scan.csv``            逐次运行原始数据集（含种子）
``result/tables/w4_scan_summary.csv``    每点均值/标准差
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc import metrics as M  # noqa: E402
from uavsc.distortion.bit_level import BitDistortionConfig  # noqa: E402
from uavsc.distortion.semantic_level import (  # noqa: E402
    SemanticDistortionConfig)  # noqa: E402
from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link  # noqa: E402

TAB = ROOT / "result" / "tables"

#: 扫描档位（覆盖排期 4.1 与报告表 5 的量级区间）
SCAN_LEVELS = {
    "loss": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
    "quant": list(range(3, 17)),
    "latency": [100.0, 300.0, 500.0, 800.0, 1200.0, 1600.0, 2000.0],
    "offset": [0.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0],
}


def config_for(kind: str, v: float) -> LoopConfig:
    if kind == "loss":
        return LoopConfig(bit=BitDistortionConfig(loss_prob=float(v)))
    if kind == "quant":
        return LoopConfig(bit=BitDistortionConfig(quant_bits=int(v)))
    if kind == "latency":
        return LoopConfig(bit=BitDistortionConfig(latency_ms=float(v)))
    if kind == "offset":
        return LoopConfig(
            sem=SemanticDistortionConfig(waypoint_offset_m=float(v)),
            sem_downlink=("waypoint_offset",))
    raise ValueError(kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--duration", type=float, default=1200.0)
    ap.add_argument("--seed0", type=int, default=20261012)
    args = ap.parse_args()

    link = load_frozen_link()
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    n_points = sum(len(v) for v in SCAN_LEVELS.values())
    print(f"W4.1 扫描：{n_points} 点 × {args.mc} MC = "
          f"{n_points * args.mc} 次运行，时长 {args.duration:.0f}s")

    for kind, levels in SCAN_LEVELS.items():
        for v in levels:
            cfg = config_for(kind, v)
            for k in range(args.mc):
                seed = args.seed0 + k
                r = ClosedLoop(link, cfg=cfg, seed=seed).run(args.duration)
                m = M.compute_all(r["commands"], r["telemetry"], r["reports"],
                                  args.duration)
                m.update(M.per_class_age(r["telemetry"]))
                rows.append({"distortion": kind, "value": v, "seed": seed,
                             **{kk: m.get(kk, "") for kk in METRIC_KEYS}})
            sub = [x for x in rows if x["distortion"] == kind
                   and x["value"] == v]
            succ = np.mean([x["command_success_rate"] for x in sub])
            print(f"  {kind:>8s}={v:<7g} succ={succ:.3f}")

    with (TAB / "w4_scan.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["distortion", "value", "seed"]
                           + METRIC_KEYS)
        w.writeheader()
        w.writerows(rows)

    # 汇总（每点均值/标准差）
    summary = []
    for kind, levels in SCAN_LEVELS.items():
        for v in levels:
            sub = [x for x in rows if x["distortion"] == kind
                   and x["value"] == v]
            rec = {"distortion": kind, "value": v, "n": len(sub)}
            for kk in METRIC_KEYS:
                vals = [float(x[kk]) for x in sub
                        if x[kk] not in ("", None) and np.isfinite(float(x[kk]))]
                # 后缀用 _avg/_sd：指标名本身可能已含 "_mean"，再拼 "_mean" 会重复
                rec[f"{kk}_avg"] = float(np.mean(vals)) if vals else float("nan")
                rec[f"{kk}_sd"] = float(np.std(vals)) if vals else float("nan")
            summary.append(rec)
    with (TAB / "w4_scan_summary.csv").open("w", newline="",
                                            encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"[ok] {TAB/'w4_scan.csv'}  ({len(rows)} 行)")
    print(f"[ok] {TAB/'w4_scan_summary.csv'}  ({len(summary)} 点)")
    return 0


#: 逐点记录的指标列（含三类业务口径）
METRIC_KEYS = [
    "command_success_rate",
    "closed_loop_period_ms_mean", "closed_loop_period_ms_p95",
    "waypoint_error_m_mean", "waypoint_error_m_max",
    "mission_time_s", "pos_error_accum_m",
    "telem_aoi_ms_mean", "telem_aoi_ms_p95",
    "report_interval_compliance", "report_count",
    "field_completeness", "spatiotemporal_integrity",
    "s_aoi_ms_mean", "t_aoi_ms_mean",
]

if __name__ == "__main__":
    raise SystemExit(main())
