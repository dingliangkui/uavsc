"""W3 实验矩阵：闭环 + 比特级/语义级失真 → 指标日志 + 图表。

用法::

    python scripts/w3_run.py                 # 默认 1200 s（与冻结 L(t) 等长）
    python scripts/w3_run.py --duration 600

产出
----
``result/tables/w3_metrics.{json,csv}``   指标日志（schema 版本化）
``result/figures/w3_01…w3_05*.png``       五张图
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 中文字体（避免图中汉字变豆腐块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc import metrics as M  # noqa: E402
from uavsc.distortion.bit_level import (LATENCY_MS_RANGE, LOSS_RANGE,
                                        QUANT_BITS_RANGE, BitDistortionConfig,
                                        BitLevelDistorter)  # noqa: E402
from uavsc.distortion.semantic_level import SEMANTIC_TYPES  # noqa: E402
from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link  # noqa: E402

FIG = ROOT / "result" / "figures"
TAB = ROOT / "result" / "tables"


def build_matrix():
    """返回 [(name, kind, x, cfg, uplink_sem)] 实验矩阵。"""
    rows = [("baseline", "baseline", 0.0, LoopConfig(), ())]
    for p in np.linspace(LOSS_RANGE[0], LOSS_RANGE[1], 7):
        rows.append((f"loss_{p:.2f}", "loss", float(p),
                     LoopConfig(bit=BitDistortionConfig(loss_prob=float(p))),
                     ()))
    for b in range(QUANT_BITS_RANGE[0], QUANT_BITS_RANGE[1] + 1):
        rows.append((f"quant_{b:02d}", "quant", float(b),
                     LoopConfig(bit=BitDistortionConfig(quant_bits=int(b))),
                     ()))
    for ms in (100.0, 300.0, 500.0, 800.0, 1200.0, 1600.0, 2000.0):
        rows.append((f"lat_{int(ms)}", "latency", float(ms),
                     LoopConfig(bit=BitDistortionConfig(latency_ms=float(ms))),
                     ()))
    sem_map = {
        "sem_waypoint_offset": (("waypoint_offset",), ()),
        "sem_mode_confusion": (("mode_confusion",), ()),
        "sem_priority_inversion": (("priority_inversion",), ()),
        "sem_regulatory_field_loss": ((), ("regulatory_field_loss",)),
    }
    for name, (dl, ul) in sem_map.items():
        rows.append((name, "semantic", 0.0,
                     LoopConfig(sem_downlink=dl, sem_uplink=ul), ul))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=1200.0)
    ap.add_argument("--seed", type=int, default=20261012)
    args = ap.parse_args()
    dur = args.duration

    link = load_frozen_link()
    print(f"W3 实验矩阵：{len(build_matrix())} 组，时长 {dur:.0f}s，"
          f"链路冻结件可用率 {float(np.mean(link['available']))*100:.2f}%")

    records, extras = [], {}
    for name, kind, x, cfg, ul in build_matrix():
        cl = ClosedLoop(link, cfg=cfg, seed=args.seed)
        r = cl.run(dur)
        m = M.compute_all(r["commands"], r["telemetry"], r["reports"], dur)
        rec = M.MetricsRecorder(M.ExperimentMeta(
            scenario=name, config=kind, seed=args.seed,
            extra={"x": x, "duration_s": dur}))
        rec.set_metrics(m)
        records.append(rec.as_record())
        extras[name] = {"kind": kind, "x": x, "run": r, "metrics": m}
        cc = m["report_interval_compliance"]
        print(f"  {name:>26s}  succ={m['command_success_rate']:.2f} "
              f"err={m['waypoint_error_m_mean']:6.1f}m "
              f"period={m['closed_loop_period_ms_mean']/1e3:5.2f}s "
              f"aoi={m['telem_aoi_ms_mean']:6.0f}ms comp={cc:.3f}")

    # ---- 落盘 -----------------------------------------------------------
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "w3_metrics.json").write_text(
        __import__("json").dumps(records, ensure_ascii=False, indent=2,
                                 default=str), encoding="utf-8")
    keys = ["scenario", "config", "seed"] + list(M.METRIC_SPECS.keys())
    with (TAB / "w3_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for rec in records:
            row = [rec["scenario"], rec["config"], rec["seed"]]
            row += [rec["metrics"].get(k, "") for k in M.METRIC_SPECS]
            w.writerow(row)
    print(f"[ok] {TAB/'w3_metrics.json'}")
    print(f"[ok] {TAB/'w3_metrics.csv'}")

    _figures(link, extras, dur, args.seed)
    return 0


# --------------------------------------------------------------------------
def _figures(link, extras, dur, seed):
    FIG.mkdir(parents=True, exist_ok=True)
    t = np.asarray(link["t_s"])
    avail = np.asarray(link["available"]).astype(float)
    rate = np.asarray(link["rate_bps"])

    # w3_01 闭环时序
    r = extras["baseline"]["run"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].step(t, rate, where="post", color="#185FA5", lw=1)
    ax[0].fill_between(t, 0, 2400, where=avail < 0.5, color="#E24B4A",
                       alpha=0.25, step="post")
    ax[0].set_ylabel("r(t) / bps")
    ax[0].set_title("W3 闭环时序（baseline，红带=链路中断）")
    cmds = r["commands"]
    ts = [c["t_sent"] for c in cmds]
    tc = [c["t_confirm"] for c in cmds if c["t_confirm"] is not None]
    ax[1].plot(ts, [1] * len(ts), "|", color="#854F0B", ms=12,
               label="指令发出")
    ax[1].plot(tc, [0] * len(tc), "|", color="#0F6E56", ms=12,
               label="地面确认")
    ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["确认", "发出"])
    ax[1].legend(loc="center right", fontsize=8)
    te = [x for x in r["telemetry"] if x["cls"] == "s"]
    if te:
        ax[2].scatter([x["t_recv"] for x in te],
                      [(x["t_recv"] - x["t_sent"]) * 1e3 for x in te],
                      s=6, color="#534AB7")
    ax[2].set_ylabel("遥测 AoI / ms"); ax[2].set_xlabel("t / s")
    fig.tight_layout(); fig.savefig(FIG / "w3_01_closed_loop_timeline.png", dpi=130)
    plt.close(fig)

    # w3_02 量化曲线
    qs = [e for e in extras.values() if e["kind"] == "quant"]
    qs.sort(key=lambda e: e["x"])
    xs = [e["x"] for e in qs]
    fig, a1 = plt.subplots(figsize=(8, 4.5))
    a1.plot(xs, [e["metrics"]["waypoint_error_m_mean"] for e in qs], "o-",
            color="#185FA5", label="配准误差 / m")
    a1.set_xlabel("量化位宽 / bit"); a1.set_ylabel("配准误差 / m", color="#185FA5")
    a1.set_yscale("log")
    a2 = a1.twinx()
    a2.plot(xs, [e["metrics"]["command_success_rate"] for e in qs], "s--",
            color="#A32D2D", label="指令成功率")
    a2.set_ylabel("指令成功率", color="#A32D2D"); a2.set_ylim(-0.05, 1.05)
    a1.set_title("量化位宽 → 配准误差与成功率")
    fig.tight_layout(); fig.savefig(FIG / "w3_02_quant_curve.png", dpi=130)
    plt.close(fig)

    # w3_03 丢包曲线
    ls = [e for e in extras.values() if e["kind"] == "loss"]
    ls.sort(key=lambda e: e["x"])
    xs = [e["x"] * 100 for e in ls]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, [e["metrics"]["command_success_rate"] for e in ls], "o-",
            color="#3B6D11", label="指令成功率")
    ax.plot(xs, [e["metrics"]["report_interval_compliance"] for e in ls], "s-",
            color="#993C1D", label="报送间隔达标率")
    ax.set_xlabel("丢包率 / %"); ax.set_ylabel("比率"); ax.set_ylim(-0.05, 1.05)
    ax.set_title("丢包率 → 控制/监管指标"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "w3_03_loss_curve.png", dpi=130)
    plt.close(fig)

    # w3_04 语义失真对比
    sem = [extras[f"sem_{k}"] for k in ("waypoint_offset", "mode_confusion",
                                        "priority_inversion",
                                        "regulatory_field_loss")]
    labels = ["航点偏移\n200m", "模式误切换", "优先级颠倒", "监管字段缺失"]
    err = [s["metrics"]["waypoint_error_m_mean"] for s in sem]
    succ = [s["metrics"]["command_success_rate"] for s in sem]
    integ = [s["metrics"]["spatiotemporal_integrity"] for s in sem]
    xi = np.arange(4)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(xi - 0.22, succ, 0.22, label="指令成功率", color="#3B6D11")
    ax.bar(xi, integ, 0.22, label="时空基准完好性", color="#185FA5")
    ax.bar(xi + 0.22, [e / 300.0 for e in err], 0.22,
           label="配准误差/300m", color="#A32D2D")
    ax.set_xticks(xi); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_title("四类语义失真的系统影响"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "w3_04_semantic_bars.png", dpi=130)
    plt.close(fig)

    # w3_05 时延 → AoI / 闭环周期
    la = [e for e in extras.values() if e["kind"] == "latency"]
    la.sort(key=lambda e: e["x"])
    xs = [e["x"] for e in la]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, [e["metrics"]["telem_aoi_ms_mean"] for e in la], "o-",
            color="#534AB7", label="遥测 AoI 均值")
    ax.plot(xs, [e["metrics"]["telem_aoi_ms_p95"] for e in la], "^--",
            color="#7F77DD", label="遥测 AoI P95")
    ax.plot(xs, [e["metrics"]["closed_loop_period_ms_mean"] for e in la], "s-",
            color="#854F0B", label="闭环周期均值")
    ax.set_xlabel("注入时延 / ms"); ax.set_ylabel("ms")
    ax.set_title("时延 → AoI 与闭环周期"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "w3_05_latency_aoi.png", dpi=130)
    plt.close(fig)
    print(f"[ok] {FIG}/w3_01…w3_05*.png")


if __name__ == "__main__":
    raise SystemExit(main())
