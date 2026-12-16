"""W6 实验矩阵：收敛性与鲁棒性验证 → 结果 + 图表。

用法::

    python scripts/w6_run.py                 # 默认 1200 s（与冻结 L(t) 等长）
    python scripts/w6_run.py --duration 600

产出
----
``result/tables/w6_results.json``          五任务的汇总结果
``result/tables/w6_link_sensitivity.csv``  6.2 敏感性数据
``result/tables/w6_compute_tiers.csv``     6.3 三边权衡数据
``result/tables/w6_beidou_params.csv``     6.4 四参数数据
``result/tables/w6_stress_failures.csv``   6.5 失守时刻清单
``result/figures/w6_01…w6_07*.png``        七张图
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

from uavsc.onboard.allocator import run_lyapunov  # noqa: E402
from uavsc.channel.state import load_all_configs  # noqa: E402
from uavsc.loop import load_frozen_link  # noqa: E402
from uavsc.shared.formulation import OptParams  # noqa: E402
from uavsc.robustness import (BeidouSensitivity, algorithm_comparison,  # noqa: E402
                              convergence_report, drl_sample_efficiency,
                              four_parameter_scan, link_metrics,
                              optimality_gap, perturb_family, perturb_link,
                              run_stress, scan_compute_tiers)  # noqa: E402

TRAFFIC = "params/traffic.yaml"
TOPS = 1.5
#: 6.2 敏感性是否启用北斗（与正文主方案一致）
BEIDOU = True


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"[ok] {path} ({len(rows)} 行)")


# --------------------------------------------------------------------------
# 图
# --------------------------------------------------------------------------
def fig_gap(gap: dict, cmp_: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    rel = np.asarray(gap["gap_curve"])
    cum = np.asarray(gap["gap_cumulative"])
    ax.plot(np.arange(rel.size), rel, lw=0.8, color="0.7", label="逐时隙相对间隙")
    ax.plot(np.arange(cum.size), cum, lw=2, color="tab:red",
            label="累计均值（收敛判据）")
    ax.axhline(gap["gap_stable_upper_bound"], ls="--", lw=1.2,
               color="tab:orange",
               label=f"稳定上界 {gap['gap_stable_upper_bound']:.3f}")
    ax.axhline(gap["gap_mean"], ls=":", lw=1.2, color="tab:blue",
               label=f"全时均值 {gap['gap_mean']:.4f}")
    ax.set_xlabel("时隙")
    ax.set_ylabel("最优性间隙 (离线−在线)/离线")
    ax.set_title(f"(a) 最优性间隙收敛曲线（收敛={gap['gap_converged']}）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    labels = ["任务价值\n(归一化目标)", "硬约束\n达标率"]
    ly = [cmp_["lyapunov_objective_deliverable"], cmp_["lyapunov_feasible_frac"]]
    po = [cmp_["pomdp_objective"], cmp_["pomdp_feasible_frac"]]
    x = np.arange(2)
    w = 0.36
    b1 = ax.bar(x - w / 2, ly, w, label="Lyapunov 在线", color="tab:blue")
    b2 = ax.bar(x + w / 2, po, w, label="POMDP 基线", color="tab:orange")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("(b) 在线解 vs POMDP 基线")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("W6.1 收敛性与最优性间隙：Lyapunov 在线解逼近离线最优",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_sample_eff(eff: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = [r["training_slots"] for r in eff]
    ax.plot(x, [r["eval_mean_objective"] for r in eff], "-o", label="评估目标值")
    ax.set_xscale("log")
    ax.set_xlabel("训练样本量（时隙，对数轴）")
    ax.set_ylabel("评估目标值")
    for xx, r in zip(x, eff):
        ax.annotate(f"{r['eval_mean_objective']:.3f}", (xx, r["eval_mean_objective"]),
                    textcoords="offset points", xytext=(0, 7), fontsize=8)
    ax.set_title("W6.1 DRL 样本效率曲线（POMDP 基线，无训练即用的 Lyapunov 为对照）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_sensitivity(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    groups = {"D1": "档位跳变更快", "D2": "中断更频繁", "D3": "中断更长"}
    specs = [(r, g) for r in rows for g in groups if r["扰动"].startswith(g)]
    for ax, (g, name) in zip(axes, groups.items()):
        sub = [r for r in rows if r["扰动"].startswith(g)]
        if not sub:
            continue
        x = [r["强度档"] for r in sub]
        ax.plot(x, [r["feasible_frac"] for r in sub], "-o", color="tab:red",
                label="硬约束达标率")
        ax.set_xlabel("扰动强度档")
        ax.set_ylabel("硬约束达标率", color="tab:red")
        ax.set_ylim(0.8, 1.0)
        ax.tick_params(axis="y", labelcolor="tab:red")
        ax2 = ax.twinx()
        if g == "D1":
            ax2.plot(x, [r["switch_per_min"] for r in sub], "-s",
                     color="tab:blue", label="切换次数/min")
            ax2.set_ylabel("档位切换 次/min", color="tab:blue")
        else:
            ax2.plot(x, [r["outage_per_min"] for r in sub], "-s",
                     color="tab:blue", label="中断 次/min")
            ax2.plot(x, [r["outage_duty"] * 100 for r in sub], "-^",
                     color="tab:green", label="中断占空比 %")
            ax2.set_ylabel("中断频次 /min 与 占空比 %", color="tab:blue")
        ax2.tick_params(axis="y", labelcolor="tab:blue")
        ax.set_title(f"{g} {name}")
        ax.grid(alpha=0.3)
    fig.suptitle("W6.2 链路状态敏感性：三类扰动下硬约束达标率与任务价值的退化",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_compute(cs: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    colors = {"1": "tab:red", "1.5": "tab:orange", "2": "tab:green"}
    for t, v in cs["per_tier"].items():
        u = v["uniform_rows"]
        ax.plot([r["total_bits"] for r in u],
                [r["objective"] for r in u], "-o", ms=3,
                color=colors.get(t, "0.5"), label=f"{t} TOPS")
        lm = v["uniform"]["lam_max"]
        pt = max((r for r in u if r["lam"] <= lm + 1e-9), key=lambda r: r["lam"])
        ax.plot([pt["total_bits"]], [pt["objective"]], "*", ms=14,
                color=colors.get(t, "0.5"), mec="k")
    ax.axvline(584.1, ls="--", lw=1, color="0.5")
    ax.text(590, 0.80, "S2 语义码 584 bps", fontsize=8, color="0.35")
    ax.set_xlabel("上链语义码率 (bps)")
    ax.set_ylabel("任务价值（归一化目标）")
    ax.set_title("(a) 三边权衡曲线族（★=各档可达 λ 上界）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    tiers = list(cs["per_tier"])
    x = np.arange(len(tiers))
    lam = [cs["per_tier"][t]["uniform"]["lam_max"] for t in tiers]
    b = ax.bar(x, lam, color=[colors.get(t, "0.5") for t in tiers])
    for bb, v in zip(b, lam):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", fontsize=9)
    ax.axhline(1.0, ls=":", color="0.6")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t} TOPS" for t in tiers])
    ax.set_ylabel("可达保真度标量 λ_max")
    ax.set_ylim(0, 1.15)
    ax.set_title(f"(b) 各算力档保真度上界（满保真需 "
                 f"{cs['full_fidelity']['tops_required']:.2f} TOPS）")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("W6.3 算力档位—语义码率—任务价值三边权衡", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_beidou(sc: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    t_rec = sc["latency"][0]["t_rec_max_s"]
    ax = axes[0, 0]
    names = [r["取值"] for r in sc["frame_bits"]]
    cov = [r["backfill_rate_coverage"] for r in sc["frame_bits"]]
    ax.bar(names, cov, color=["tab:orange", "tab:green"])
    for i, v in enumerate(cov):
        ax.text(i, v + 0.03, f"{v:.1%}", ha="center", fontsize=9)
    ax.axhline(1.0, ls="--", color="tab:red", lw=1.2)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("补报速率覆盖率")
    ax.set_title("(a) 帧长：560 vs 14000 bit")

    ax = axes[0, 1]
    f = [r["frames_per_min"] for r in sc["admission"]]
    gap = [r["main_channel_shortfall_x"] for r in sc["admission"]]
    cov2 = [r["backfill_rate_coverage"] for r in sc["admission"]]
    ax.plot(f, gap, "-o", label="主通道替代缺口（倍）")
    ax.plot(f, cov2, "-s", label="补报速率覆盖率")
    ax.set_xscale("log")
    ax.axhline(1.0, ls="--", color="tab:red", lw=1.2)
    ax.set_xlabel("准入频次（帧/min，对数轴）")
    ax.set_title("(b) 准入频次")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 0]
    L = [r["latency_s"] for r in sc["latency"]]
    leff = [r["latency_eff_s"] for r in sc["latency"]]
    ax.plot(L, leff, "-o", label="期望投递时延 L/ack")
    ax.axhline(t_rec, ls="--", color="tab:red", lw=1.2, label="补报期限 T_rec")
    ax.scatter([sc["boundary"]["latency_ceiling_s"]], [t_rec],
               marker="*", s=140, color="tab:green", zorder=5,
               label=f"时延天花板 {sc['boundary']['latency_ceiling_s']:.2f} s")
    ax.set_xlabel("单程时延 (s)")
    ax.set_ylabel("时延 (s)")
    ax.set_title("(c) 时延")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    p = [r["ack_success_prob"] for r in sc["ack"]]
    le = [r["latency_eff_s"] for r in sc["ack"]]
    ax.plot(p, le, "-o", color="tab:purple")
    ax.axhline(t_rec, ls="--", color="tab:red", lw=1.2,
               label="补报期限 T_rec")
    ax.axvline(sc["boundary"]["ack_floor"], ls=":", color="tab:green", lw=1.4,
               label=f"回执率地板 {sc['boundary']['ack_floor']:.2f}")
    ax.set_xlabel("弱确认回执成功率")
    ax.set_ylabel("期望投递时延 (s)")
    ax.set_title("(d) 弱确认")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("W6.4 北斗短报文四参数敏感性：兜底/应急通道而非主通道",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_stress(stress: dict, link: dict, stress_link: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8))
    t = np.asarray(stress_link["t_s"])
    rate = np.asarray(stress_link["rate_bps"])
    avail = np.asarray(stress_link["available"], dtype=bool)
    ax.plot(t, rate, lw=0.8, color="tab:blue", label="速率档位 r(t)")
    ax.fill_between(t, 0, 2400, where=~avail, color="tab:red", alpha=0.25,
                    label="链路不可用 a(t)=0")
    for s in stress["segments"]:
        ax.axvspan(s["t_start"], s["t_end"], color="0.9", alpha=0.35, zorder=0)
        ax.text((s["t_start"] + s["t_end"]) / 2, 2200,
                f"{s['label']}\n可用 {s['available_frac']:.2f}",
                ha="center", fontsize=8)
    ff = stress["failure"]["first_failure"]
    if ff:
        ax.axvline(ff["t_s"], ls="--", color="k", lw=1.2,
                   label=f"首次失守 t={ff['t_s']:.0f}s")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("速率 (bps)")
    ax.set_ylim(0, 2600)
    ax.set_title("W6.5 极端工况压测：长驻最低档 + 信道持续恶化 + 连续多次切换")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_stress_attr(stress: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    labels = list(stress["failure"]["stage_available_frac"])
    vals = [stress["failure"]["stage_available_frac"][k] for k in labels]
    short = [k.split("（")[0][:16] for k in labels]
    b = ax.bar(short, vals, color=["tab:green", "tab:orange", "tab:red"])
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontsize=9)
    ax.axhline(1.0, ls=":", color="0.6")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("链路可用率 → C3 达标率上界")
    ax.set_title("(a) 分段可用率（C3 合规天花板）")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    cnt = stress["failure"]["by_stage"]
    keys = list(cnt)
    ax.barh([k.split("（")[0][:16] for k in keys], [cnt[k] for k in keys],
            color="tab:red", alpha=0.85)
    for i, k in enumerate(keys):
        ax.text(cnt[k], i, f" {cnt[k]}", va="center", fontsize=9)
    ax.set_xlabel("失守时隙数（20 ms 采样）")
    ax.set_title(f"(b) 失守归因：共 {stress['failure']['n_failure_slots']} 个"
                 f"时隙，全部为「中断期容量归零」")
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("W6.5 压测失守归因", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=1200.0)
    ap.add_argument("--quick", action="store_true", help="缩短 DRL 训练预算")
    args = ap.parse_args()
    dur = args.duration

    out_t = ROOT / "result" / "tables"
    out_f = ROOT / "result" / "figures"
    out_f.mkdir(parents=True, exist_ok=True)

    p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    _, _, _, rate_cfg, ho_cfg, _ = load_all_configs(ROOT / "params")

    results: dict = {"duration_s": dur, "compute_tops": TOPS,
                     "beidou": BEIDOU}
    t0 = time.time()

    # ---- 6.1 收敛性与最优性间隙 ----------------------------------------
    print("[6.1] 最优性间隙 + DRL 样本效率 …")
    # 间隙按**卫星通道口径**比较（两侧均不含北斗）：离线侧对北斗是窗口内
    # 择时投放（有后见性），在线侧为需求触发，二者不同源；若混用，个别
    # 时隙会出现相对间隙 1.0 的伪影。北斗的贡献另由 5.2/5.6 单独量化。
    gap_full = optimality_gap(p, link, ROOT / TRAFFIC, tops=TOPS, seed=1,
                              duration_s=dur, beidou=False)
    gap = {k: v for k, v in gap_full.items()
           if not isinstance(v, np.ndarray)}          # JSON 可序列化部分
    budgets = (10, 20) if args.quick else (10, 20, 40, 80)
    eff = drl_sample_efficiency(p, link, ROOT / TRAFFIC, budgets, tops=TOPS,
                                seed=1, slots_per_episode=300)
    cmp_ = algorithm_comparison(p, link, ROOT / TRAFFIC, tops=TOPS, seed=1)
    results["6.1_convergence"] = {"gap": gap, "sample_efficiency": eff,
                                  "comparison": cmp_}
    fig_gap(gap_full, cmp_, out_f / "w6_01_gap_convergence.png")
    fig_sample_eff(eff, out_f / "w6_02_drl_sample_efficiency.png")

    # ---- 6.2 链路状态敏感性 --------------------------------------------
    print("[6.2] 链路扰动族（3 档 × 3 类）…")
    fam = perturb_family(level=3)
    rows: list[dict] = []
    for spec in fam:
        lk = perturb_link(link, spec, rate_cfg, ho_cfg)
        m = link_metrics(lk, rate_cfg)
        r = run_lyapunov(p, lk, ROOT / TRAFFIC, seed=1, duration_s=dur,
                         compute_tops=TOPS, beidou=BEIDOU)
        strength = 0
        if "·" in spec.name:
            strength = int(spec.name.split("·")[1])
        rows.append({
            "扰动": spec.name, "强度档": strength,
            "available_frac": m["available_frac"],
            "outage_frac": m["outage_frac"], "outage_duty": m["outage_frac"],
            "outage_per_min": m["outage_per_min"], "n_outage": m["n_outage"],
            "switch_per_min": m["switch_per_min"], "n_switch": m["n_switch"],
            "mean_rate_bps": m["mean_rate_bps"],
            "feasible_frac": r["feasible_frac"],
            "infeasible_slots": r["infeasible_slots"],
            "mean_objective": r["mean_objective"],
        })
    _write_csv(out_t / "w6_link_sensitivity.csv", rows)
    results["6.2_link_sensitivity"] = rows
    fig_sensitivity(rows, out_f / "w6_03_link_sensitivity.png")

    # ---- 6.3 算力三边权衡 ----------------------------------------------
    print("[6.3] 算力三档三边权衡 …")
    cs = scan_compute_tiers(p, link)
    _write_csv(out_t / "w6_compute_tiers.csv", cs["rows"])
    results["6.3_compute_tradeoff"] = {
        "tiers": cs["tiers"], "lam_max_span": cs["lam_max_span"],
        "full_fidelity": cs["full_fidelity"],
        "cap_feasible_frac": cs["cap_feasible_frac"],
        "per_tier": {t: {"phi_upper": v["phi_upper"], "c6": v["c6"],
                         "uniform": v["uniform"],
                         "objective_at_upper_bound": v["objective_at_upper_bound"]}
                     for t, v in cs["per_tier"].items()},
    }
    fig_compute(cs, out_f / "w6_04_compute_tradeoff.png")

    # ---- 6.4 北斗四参数 ------------------------------------------------
    print("[6.4] 北斗短报文四参数 …")
    sc = four_parameter_scan(link, BeidouSensitivity())
    _write_csv(out_t / "w6_beidou_params.csv",
               [{**{"扫描": "帧长"}, **r} for r in sc["frame_bits"]]
               + [{**{"扫描": "准入频次"}, **r} for r in sc["admission"]]
               + [{**{"扫描": "时延"}, **r} for r in sc["latency"]]
               + [{**{"扫描": "弱确认"}, **r} for r in sc["ack"]])
    results["6.4_beidou"] = sc
    fig_beidou(sc, out_f / "w6_05_beidou_params.png")

    # ---- 6.5 极端工况压测 ----------------------------------------------
    print("[6.5] 极端工况压测 …")
    stress = run_stress(p, link, ROOT / TRAFFIC, rate_cfg, ho_cfg, seed=1,
                        tops=TOPS, duration_s=dur)
    _write_csv(out_t / "w6_stress_failures.csv", stress["failure_slots"])
    stress_link, _ = None, None
    from uavsc.robustness.stress import build_stress_link
    stress_link, _ = build_stress_link(link, rate_cfg, ho_cfg, 1)
    results["6.5_stress"] = {k: v for k, v in stress.items()
                             if k != "failure_slots"}
    fig_stress(stress, link, stress_link, out_f / "w6_06_stress_timeline.png")
    fig_stress_attr(stress, out_f / "w6_07_stress_attribution.png")

    (out_t / "w6_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print(f"[ok] {out_t / 'w6_results.json'}")
    print(f"总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
