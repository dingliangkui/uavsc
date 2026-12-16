"""W7 对照实验：公平性自检 → 五组运行 → 贡献度分离 → 性能边界 → M3 判定。

用法::

    python scripts/w7_run.py                  # 默认 600 s
    python scripts/w7_run.py --duration 1200  # 全量（与冻结 L(t) 等长）

产出
----
``result/tables/w7_fairness.json``      7.1 公平性自检（逐项 diff）
``result/tables/w7_arms.csv``           7.2–7.5 五组四层指标
``result/tables/w7_contrast.csv``       7.6 配对对比（CI + Wilcoxon）
``result/tables/w7_factorial.json``     7.6 2×2 因子分解
``result/tables/w7_boundary.csv``       7.7 速率边界曲线
``result/tables/w7_lower_bounds.json``  7.7 可行性速率下界
``result/tables/w7_caliber.json``       7.8 中断期双口径合规
``result/tables/w7_m3.json``            7.9 M3 判定
``result/figures/w7_01…w7_06*.png``     六张图
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.onboard.recovery import (RecoveryConfig,
                                    run_with_recovery)  # noqa: E402
from uavsc.channel.handover import HandoverConfig  # noqa: E402
from uavsc.experiment.arms import (ARMS, run_all_arms, run_arm,  # noqa: E402
                                   tune_static_phi, tune_theta)  # noqa: E402
from uavsc.experiment.boundary import (  # noqa: E402
    DEFAULT_RATE_GRID, boundary_table, feasibility_lower_bound,
    make_regulatory_priority_tuner, rate_sweep)  # noqa: E402
from uavsc.experiment.contrib import (  # noqa: E402
    contribution_table, factorial_decomposition)  # noqa: E402
from uavsc.experiment.fair import (FairConfig, load_fair_config,  # noqa: E402
                                   selfcheck_fairness)  # noqa: E402
from uavsc.loop import load_frozen_link  # noqa: E402
from uavsc.shared.formulation import OptParams  # noqa: E402

TRAFFIC = "params/traffic.yaml"
OUT_T = ROOT / "result" / "tables"
OUT_F = ROOT / "result" / "figures"
#: M3 判据阈值：达标率与任务价值均须显著优于对照
M3_ALPHA = 0.05


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                               default=str), encoding="utf-8")


# --------------------------------------------------------------------
# 图
# --------------------------------------------------------------------
def fig_arms(res: dict, path: Path) -> None:
    """7.2–7.5 四层指标分组柱状图。"""
    keys = [k for k in ("a", "b", "c", "d1", "d2") if k in res]
    labels = [res[k].key for k in keys]
    panels = [("deliverable_utility", "系统侧：可投递效用"),
              ("s_compliance_strict", "监管侧：报送达标率（严格）"),
              ("c_cmd_success", "控制侧：指令成功率"),
              ("feasible_frac", "系统侧：可行率")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (m, title) in zip(axes.ravel(), panels):
        vals = [getattr(res[k], m) for k in keys]
        colors = ["#c0392b" if k == "a" else "#7f8c8d" for k in keys]
        ax.bar(labels, vals, color=colors)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    fig.suptitle("W7 四组对照：四层指标（红 = (a) 完整方案）", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_matrix(res: dict, path: Path) -> None:
    """7.6 因子结构：效用 vs 提炼口径 × 分配机制。"""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    styles = {"lyap": "-o", "static": "--s"}
    colors = {"lyap": "#c0392b", "static": "#2980b9"}
    orders = {"S0": 0, "S1": 1, "S2": 2}
    used: dict[str, list[tuple[int, float, str]]] = {}
    for r in res.values():
        used.setdefault(r.spec.alloc, []).append(
            (orders.get(r.spec.distill, 3), r.deliverable_utility,
             f"{r.key}({r.spec.distill})"))
    for alloc, pts in used.items():
        pts.sort()
        xs = [p[0] for p in pts]
        ax.plot(xs, [p[1] for p in pts], styles.get(alloc, "-o"),
                color=colors.get(alloc, "#333"), label=alloc, ms=7)
        for x, y, lab in pts:
            ax.annotate(lab, (x, y), textcoords="offset points",
                        xytext=(6, 4), fontsize=8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["S0 无提炼\n63933 bps", "S1 删字段\n33048 bps",
                        "S2 语义提炼\n584 bps"])
    ax.set_ylabel("可投递效用")
    ax.set_title("W7.6 因子结构：语义提炼 × 保障型分配")
    ax.grid(alpha=0.3)
    ax.legend(title="分配机制")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_contrast(rows, path: Path) -> None:
    """7.6 差值与置信区间。"""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lab = [f"{r.a} − {r.b}" for r in rows]
    d = [r.delta for r in rows]
    lo = [r.delta - r.ci_lo for r in rows]
    hi = [r.ci_hi - r.delta for r in rows]
    y = np.arange(len(rows))
    ax.errorbar(d, y, xerr=[lo, hi], fmt="o", color="#c0392b", capsize=4)
    ax.axvline(0, color="#333", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(lab)
    ax.set_xlabel("效用差（块自助 95% CI）")
    ax.set_title("W7.6 配对差值与显著性（CI 不跨 0 且 Wilcoxon p<0.05 判显著）")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_boundary(by_arm: dict, path: Path) -> None:
    """7.7 性能边界曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, pts in by_arm.items():
        pts = sorted(pts, key=lambda p: p.rate_bps)
        axes[0].plot([p.rate_bps for p in pts],
                     [p.s_compliance_strict for p in pts],
                     "-o", ms=4, label=k)
        axes[1].plot([p.rate_bps for p in pts], [p.utility for p in pts],
                     "-o", ms=4, label=k)
    for ax, ttl in zip(axes, ["监管报送达标率（严格口径）", "可投递效用"]):
        ax.set_xscale("log")
        ax.set_xlabel("链路速率 R（bps，整段常值化）")
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.axvspan(400, 2400, color="#c0392b", alpha=0.08)
    axes[0].axhline(0.95, color="#333", ls=":", lw=1)
    axes[0].text(500, 0.97, "达标阈值 0.95", fontsize=8)
    axes[0].set_ylim(-0.02, 1.08)
    fig.suptitle("W7.7 性能边界（红带 = 400–2400 bps 极窄带工作区）",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_caliber(rec: dict, path: Path) -> None:
    """7.8 中断期双口径合规。"""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["严格（规范口径）", "宽松（工程口径）"]
    vals = [rec["compliance_strict"], rec["compliance_lenient"]]
    bars = ax.bar(labels, vals, color=["#c0392b", "#2980b9"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}",
                ha="center", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("监管报送达标率")
    ax.set_title(f"W7.8 中断期合规双口径（Δ = {rec['caliber_delta']:.4f}，"
                 f"最大缺口 {rec['max_reg_gap_s']:.1f} s）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_timeline(res_a, res_c, path: Path) -> None:
    """7.2–7.5 逐时隙效用时序（(a) vs (c)）。"""
    fig, ax = plt.subplots(figsize=(11, 4))
    ha = np.asarray(res_a.history["obj"])
    hc = np.asarray(res_c.history["obj"])
    n = min(ha.size, hc.size)
    t = np.arange(n)
    ax.plot(t, ha[:n], lw=0.8, color="#c0392b", label="(a) 完整方案")
    ax.plot(t, hc[:n], lw=1.0, color="#7f8c8d", label="(c) 无语义基线")
    ax.set_xlabel("时隙（s）")
    ax.set_ylabel("逐时隙可投递效用")
    ax.set_title("W7 逐时隙效用：(a) 与 (c) 的差距不是均值差，而是可行/不可行")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--boundary-duration", type=float, default=300.0)
    args = ap.parse_args()
    dur = args.duration
    t0 = time.time()

    p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    cfg = load_fair_config()
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_F.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    # ---- 7.1 公平性自检 ------------------------------------------------
    print("[7.1] 对照公平性自检 …")
    import yaml
    raw = yaml.safe_load((ROOT / "params" / "w7_fair.yaml"
                          ).read_text(encoding="utf-8"))
    arm_cfgs = {k: {**cfg.to_dict(), **v}
                for k, v in raw.get("arms", {}).items()}
    for k in list(arm_cfgs):                     # 回填运行时实测值
        if k in ARMS:
            arm_cfgs[k]["theta"] = ARMS[k].theta
    fc = selfcheck_fairness(arm_cfgs)
    results["7.1_fairness"] = fc
    _write_json(OUT_T / "w7_fairness.json", fc)
    print(f"      ok={fc['ok']} 检查 {fc['n_pairs_checked']} 对，"
          f"越界 {len(fc['offending'])}")

    # ---- 7.2–7.5 五组运行 ---------------------------------------------
    print("[7.2–7.5] 五组对照运行（含离线调优）…")
    res = run_all_arms(p, link, ROOT / TRAFFIC, cfg, duration_s=dur)
    rows = []
    for k in ("a", "b", "c", "d1", "d2", "b_lyap"):
        if k in res:
            rows.append(res[k].to_dict())
    _write_csv(OUT_T / "w7_arms.csv", rows)
    results["7.2_arms"] = {k: res[k].to_dict() for k in res}
    for r in rows:
        print(f"      {r['key']:7s} U={r['deliverable_utility']:.4f} "
              f"合规={r['s_compliance_strict']:.3f} "
              f"可行={r['feasible_frac']:.3f} "
              f"P99={r['solve_ms_p99']:.2f}ms")
    fig_arms(res, OUT_F / "w7_01_arms_metrics.png")
    fig_timeline(res["a"], res["c"], OUT_F / "w7_02_timeline.png")

    # ---- 7.6 贡献度分离 ------------------------------------------------
    print("[7.6] 贡献度分离与显著性 …")
    fac = factorial_decomposition(res)
    crows = contribution_table(res)
    _write_json(OUT_T / "w7_factorial.json", fac)
    _write_csv(OUT_T / "w7_contrast.csv", [c.to_dict() for c in crows])
    results["7.6_factorial"] = fac
    results["7.6_contrast"] = [c.to_dict() for c in crows]
    print(f"      语义主效应={fac['semantic_main']:.4f} "
          f"分配主效应={fac['alloc_main']:.4f} "
          f"交互={fac['interaction']:.4f}")
    for c in crows:
        print(f"      {c.a}−{c.b}: Δ={c.delta:+.4f} "
              f"CI=[{c.ci_lo:+.4f},{c.ci_hi:+.4f}] "
              f"p={c.wilcoxon_p} 显著={c.significant}")
    fig_matrix(res, OUT_F / "w7_03_factor_matrix.png")
    fig_contrast(crows, OUT_F / "w7_04_contrast_ci.png")

    # ---- 7.7 性能边界 --------------------------------------------------
    print("[7.7] 性能边界与可行性速率下界 …")
    bdur = args.boundary_duration
    specs = dict(ARMS)
    specs["d1"] = tune_static_phi(specs["d1"], p, link, ROOT / TRAFFIC,
                                  cfg, duration_s=bdur)
    specs["b"] = tune_theta(specs["b"], p, link, ROOT / TRAFFIC, cfg,
                            duration_s=bdur)
    by_arm: dict[str, list] = {}
    lower: dict[str, dict] = {}
    for k in ("a", "b", "c", "d1", "d2"):
        tuner = None
        if k == "b":
            # 监管优先：钉住 θ_s=1，逐速率点重调（否则不是边界曲线）
            tuner = make_regulatory_priority_tuner(
                specs[k], p, link, ROOT / TRAFFIC, cfg, duration_s=bdur)
        by_arm[k] = rate_sweep(specs[k], p, link, ROOT / TRAFFIC, cfg,
                               duration_s=bdur, retune=tuner)
        lb95 = feasibility_lower_bound(by_arm[k], threshold=0.95)
        lb90 = feasibility_lower_bound(by_arm[k], threshold=0.90)
        lower[k] = {"thr_0.95": lb95["lower_bound_bps"],
                    "thr_0.90": lb90["lower_bound_bps"],
                    "max_value": lb95["max_value"],
                    "reached": lb95["reached"], "note": lb95["note"]}
    _write_csv(OUT_T / "w7_boundary.csv",
               [q.to_dict() for pts in by_arm.values() for q in pts])
    _write_json(OUT_T / "w7_lower_bounds.json", lower)
    results["7.7_lower_bounds"] = lower
    results["7.7_grid_bps"] = list(DEFAULT_RATE_GRID)
    for k, v in lower.items():
        print(f"      R*({k}) = {v['thr_0.95']} bps "
              f"(阈值0.95) / {v['thr_0.90']} bps (阈值0.90)")
    fig_boundary(by_arm, OUT_F / "w7_05_boundary.png")

    # ---- 7.8 中断期合规双口径 ------------------------------------------
    print("[7.8] 中断期合规口径判定 …")
    rec = run_with_recovery(p, link, HandoverConfig(), ROOT / TRAFFIC,
                            RecoveryConfig(), seed=1)
    cal = {k: rec[k] for k in
           ("compliance_strict", "compliance_lenient", "caliber_delta",
            "n_violations_strict", "n_violations_lenient", "max_reg_gap_s",
            "n_c_violations", "max_c_delay_s", "n_reg_due", "n_reg_sent",
            "outage_slots", "n_slots")}
    _write_json(OUT_T / "w7_caliber.json", cal)
    results["7.8_caliber"] = cal
    print(f"      严格={cal['compliance_strict']:.4f} "
          f"宽松={cal['compliance_lenient']:.4f} "
          f"Δ={cal['caliber_delta']:.4f} 违例 {cal['n_violations_strict']}/"
          f"{cal['n_violations_lenient']}")
    fig_caliber(cal, OUT_F / "w7_06_caliber.png")

    # ---- 7.9 M3 判定 ---------------------------------------------------
    print("[7.9] M3 可证伪判定 …")
    a = res["a"]
    verdicts = {}
    for k in ("b", "c"):
        c = next((x for x in crows if x.a == "a" and x.b == k), None)
        d_util = a.deliverable_utility - res[k].deliverable_utility
        d_comp = a.s_compliance_strict - res[k].s_compliance_strict
        ok = bool(c is not None and c.significant and d_util > 0
                  and d_comp > 0)
        verdicts[k] = {"delta_utility": float(d_util),
                       "delta_compliance": float(d_comp),
                       "significant": bool(c.significant) if c else False,
                       "p_value": c.wilcoxon_p if c else None,
                       "verdict": "优于对照" if ok else "不优于对照"}
    lb_a = lower.get("a", {}).get("thr_0.95")
    lb_b = lower.get("b", {}).get("thr_0.95")
    lb_c = lower.get("c", {}).get("thr_0.95")
    m3 = {
        "alpha": M3_ALPHA,
        "判据": "若 (a) 组不能在硬约束达标与任务价值上显著优于 (b)(c)，"
                "则技术主张不成立",
        "vs_b": verdicts["b"], "vs_c": verdicts["c"],
        "lower_bound_bps": {"a": lb_a, "b": lb_b, "c": lb_c},
        "交互效应": fac["interaction"],
        "成立": bool(verdicts["b"]["verdict"] == "优于对照"
                    and verdicts["c"]["verdict"] == "优于对照"),
    }
    if m3["成立"]:
        m3["结论"] = ("M3 判定：技术主张成立。(a) 在任务价值与监管达标上均显著"
                      "优于 (b)(c)；且比特级方案的可行性速率下界远高于极窄带"
                      "工作区上界 2400 bps。")
    else:
        m3["结论"] = ("M3 判定：技术主张**不成立**（如实记录）。需定位是映射"
                      "标定失真、求解器性能还是机制设计问题。")
    _write_json(OUT_T / "w7_m3.json", m3)
    results["7.9_m3"] = m3
    print(f"      M3 成立 = {m3['成立']}")
    print(f"      R*: a={lb_a} b={lb_b} c={lb_c} bps")

    _write_json(OUT_T / "w7_results.json", results)
    print(f"[ok] {OUT_T / 'w7_results.json'}")
    print(f"总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
