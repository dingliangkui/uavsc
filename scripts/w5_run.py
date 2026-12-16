"""W5 实验运行：形式化 / 求解器 / 在线算法 / 响应机制 / 配置库 / 对比基线。

产出
----
``result/tables/w5_results.{json,csv}``   关键指标
``result/figures/w5_01…w5_06*.png``       六张图
``result/tables/w5_config_library.json``  语义配置库
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.onboard.allocator import LyapunovConfig, run_lyapunov  # noqa: E402
from uavsc.onboard.recovery import RecoveryConfig, run_with_recovery  # noqa: E402
from uavsc.ground.drl import POMDPConfig, run_drl  # noqa: E402
from uavsc.channel.handover import HandoverConfig  # noqa: E402
from uavsc.ground.library import build_library  # noqa: E402
from uavsc.onboard.policy_runtime import RuntimePolicy  # noqa: E402
from uavsc.loop import load_frozen_link  # noqa: E402
from uavsc.ground.hierarchical import hierarchical_solve, joint_solve  # noqa: E402
from uavsc.onboard.cost_model import ComputeCostModel  # noqa: E402
from uavsc.shared.formulation import (OptParams, constraint_table,
                                      relaxation_strategy, symbol_table)  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
FIG = ROOT / "result" / "figures"
TAB = ROOT / "result" / "tables"
R_TIERS = (400.0, 600.0, 1200.0, 2400.0)


def main() -> int:
    p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    traffic = ROOT / "params" / "traffic.yaml"
    res: dict = {}

    # ---- 5.1 形式化自检 ------------------------------------------------
    res["constraints"] = constraint_table()
    res["symbols"] = symbol_table()
    res["relaxation"] = relaxation_strategy()
    print("5.1 形式化：C1–C7 齐备 =", len(res["constraints"]) == 7,
          "；符号表 =", len(res["symbols"]))

    # ---- 5.2 分层 vs 联合 ---------------------------------------------
    hier = {}
    joint = {}
    for r in R_TIERS:
        h = hierarchical_solve(p, r, True, 1.5)
        j = joint_solve(p, r, True, 1.5, grid=40)
        hier[r] = {"obj": h["result"].objective, "time_ms": h["solve_time_ms"],
                   "phi": h["decision"].phi}
        joint[r] = {"obj": j["result"].objective if j["result"] else np.nan,
                    "time_ms": j["solve_time_ms"]}
    res["hierarchical"] = hier
    res["joint"] = joint
    sp_h = np.mean([hier[r]["time_ms"] for r in R_TIERS])
    sp_j = np.mean([joint[r]["time_ms"] for r in R_TIERS])
    print(f"5.2 分层 vs 联合：耗时 {sp_h:.1f}ms vs {sp_j:.1f}ms "
          f"（{sp_j/sp_h:.0f}× 加速）")

    # ---- 5.7 三档算力三边权衡 -----------------------------------------
    cm = ComputeCostModel(p)
    trade = {}
    for tops in p.tops_tiers:
        trade[tops] = {k: cm.tradeoff_curve(k, max(0.0, tops - 0.0))
                       for k in ("c", "s", "t")}
    res["tradeoff"] = {str(k): v for k, v in trade.items()}
    tops_phi = {}
    for tops in p.tops_tiers:
        h = hierarchical_solve(p, 2400, True, tops)
        tops_phi[tops] = {"phi": h["decision"].phi,
                          "obj": h["result"].objective,
                          "cost": h["result"].total_cost}
    res["compute_tiers"] = {str(k): v for k, v in tops_phi.items()}
    print("5.7 算力三档：", {k: round(v["obj"], 4) for k, v in tops_phi.items()})

    # ---- 5.3 Lyapunov --------------------------------------------------
    lya = run_lyapunov(p, link, traffic, LyapunovConfig(), seed=1,
                       compute_tops=1.5)
    res["lyapunov"] = {k: lya[k] for k in
                       ("n_slots", "mean_objective", "feasible_frac",
                        "infeasible_slots", "solve_ms_mean",
                        "solve_ms_p99", "solve_ms_max")}
    res["lyapunov"]["mean_queue_bits"] = lya["mean_queue_bits"]
    print(f"5.3 Lyapunov：obj={lya['mean_objective']:.4f} "
          f"可行率={lya['feasible_frac']:.3f} "
          f"单步={lya['solve_ms_mean']:.2f}ms(P99 {lya['solve_ms_p99']:.1f})")

    # ---- 5.5 三层响应 --------------------------------------------------
    rec = run_with_recovery(p, link, HandoverConfig(), traffic,
                            RecoveryConfig(), seed=1)
    res["recovery"] = {k: rec[k] for k in
                       ("n_violations", "n_presend", "n_backfill",
                        "outage_slots", "outage_frac", "max_reg_gap_s",
                        "n_predicted_windows")}
    print(f"5.5 响应：违约束={rec['n_violations']} 预发送={rec['n_presend']} "
          f"补报={rec['n_backfill']}")

    # ---- 5.6 配置库 + 运行时 ------------------------------------------
    lib = build_library(p)
    lib.to_json(TAB / "w5_config_library.json")
    rt = RuntimePolicy(lib)
    bm = rt.benchmark(n=20000)
    res["config_library"] = {"n_configs": len(lib.table),
                             "coverage": lib.coverage(),
                             "lookup_us_mean": bm["us_mean"],
                             "lookup_us_p99": bm["us_p99"]}
    print(f"5.6 配置库：{len(lib.table)} 配置；查表 {bm['us_mean']:.2f}µs "
          f"(P99 {bm['us_p99']:.2f})")

    # ---- 5.4 POMDP 对比 ------------------------------------------------
    drl = run_drl(p, link, traffic, POMDPConfig(episodes=400,
                                                slots_per_episode=600),
                  seed=1)
    res["drl"] = {k: drl[k] for k in
                  ("converged_episode", "final_reward",
                   "eval_mean_objective", "lyapunov_mean_objective",
                   "n_states", "n_actions")}
    print(f"5.4 DRL：收敛@{drl['converged_episode']} "
          f"eval={drl['eval_mean_objective']:.4f} vs "
          f"Lyapunov={drl['lyapunov_mean_objective']:.4f}")

    # ---- 落盘 ----------------------------------------------------------
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "w5_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    rows = [{"block": "hier_vs_joint", "r_bps": r,
             "hier_obj": hier[r]["obj"], "hier_ms": hier[r]["time_ms"],
             "joint_obj": joint[r]["obj"], "joint_ms": joint[r]["time_ms"]}
            for r in R_TIERS]
    with (TAB / "w5_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[ok] {TAB/'w5_results.json'} / w5_results.csv")

    _figures(p, cm, trade, tops_phi, hier, joint, lya, rec, drl, bm, link)
    print(f"[ok] {FIG}/w5_01…w5_06*.png")
    return 0


# --------------------------------------------------------------------------
def _figures(p, cm, trade, tops_phi, hier, joint, lya, rec, drl, bm, link):
    FIG.mkdir(parents=True, exist_ok=True)

    # w5_01 四档 r(t) 的最优保真度
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rl = list(R_TIERS)
    width = 0.25
    for i, k in enumerate(("c", "s", "t")):
        vals = [hier[r]["phi"][k] for r in rl]
        ax.bar(np.arange(len(rl)) + (i - 1) * width, vals, width,
               label=f"φ_{k}")
    ax.set_xticks(np.arange(len(rl)))
    ax.set_xticklabels([f"{int(r)} bps" for r in rl])
    ax.set_ylabel("最优保真度 φ*"); ax.set_ylim(0, 1.05)
    ax.set_title("W5.2 分层求解：各速率档下的最优保真度")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "w5_01_rate_phi.png", dpi=130)
    plt.close()

    # w5_02 三边权衡（算力三档）
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, k in zip(axes, ("c", "s", "t")):
        for tops in p.tops_tiers:
            cur = trade[tops][k]
            ax.plot([c["phi"] for c in cur], [c["bits"] for c in cur],
                    "o-", ms=3, label=f"{tops} TOPS")
        ax.set_xlabel(f"φ_{k}"); ax.set_ylabel("码率 / bps")
        ax.set_title(f"{k} 类 保真度—码率"); ax.legend(fontsize=8)
    fig.suptitle("W5.7 算力三档下的保真度—码率—算力三边权衡", fontsize=12)
    plt.tight_layout(); plt.savefig(FIG / "w5_02_compute_tradeoff.png", dpi=130)
    plt.close()

    # w5_03 求解耗时
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.hist(lya["history"]["solve_ms"], bins=40, color="#185FA5")
    ax.axvline(100.0, color="#A32D2D", ls="--", lw=1,
               label="调度周期下限 100 ms")
    ax.set_xscale("log"); ax.set_xlabel("单步求解耗时 / ms（对数）")
    ax.set_ylabel("时隙数")
    ax.set_title(f"W5.3 Lyapunov 单步耗时分布（均值 "
                 f"{lya['solve_ms_mean']:.2f} ms，P99 {lya['solve_ms_p99']:.1f} ms）")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "w5_03_solver_time.png", dpi=130)
    plt.close()

    # w5_04 队列演化 + 目标
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    h = lya["history"]
    ax[0].plot(h["q_c"], label="Q_c 指令", lw=1)
    ax[0].plot(h["q_s"], label="Q_s 监管", lw=1)
    ax[0].plot(h["q_t"], label="Q_t 平台", lw=1)
    ax[0].set_ylabel("队列 / bit"); ax[0].legend(fontsize=8)
    ax[0].set_title("W5.3 Lyapunov：队列演化与效用")
    ax[1].plot(h["obj"], color="#3B6D11", lw=0.8)
    ax[1].set_ylabel("即时效用 Σw·v"); ax[1].set_xlabel("时隙 / s")
    plt.tight_layout(); plt.savefig(FIG / "w5_04_lyapunov_queues.png", dpi=130)
    plt.close()

    # w5_05 中断响应时序
    fig, ax = plt.subplots(figsize=(10, 4.6))
    t = np.asarray(link["t_s"])
    rate = np.asarray(link["rate_bps"])
    ax.step(t[:30000], rate[:30000], where="post", color="#185FA5", lw=0.8,
            label="r(t)")
    for ev in rec["presend_events"][:60]:
        ax.axvline(ev["t"], color="#3B6D11", alpha=0.4, lw=0.6)
    for ev in rec["backfill_events"][:60]:
        ax.axvline(ev["t"], color="#D85A30", alpha=0.4, lw=0.6)
    ax.set_xlabel("t / s"); ax.set_ylabel("r(t) / bps")
    ax.set_title("W5.5 中断三层响应：绿=星历预发送，橙=恢复补报")
    plt.tight_layout(); plt.savefig(FIG / "w5_05_recovery_timeline.png", dpi=130)
    plt.close()

    # w5_06 DRL 训练曲线 + 对比
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    rew = np.array(drl["rewards_hist"])
    ax[0].plot(rew, color="#534AB7", lw=1)
    if len(rew) > 20:
        ax[0].plot(np.convolve(rew, np.ones(20) / 20, mode="valid"),
                   color="#A32D2D", lw=1.5, label="20 回合滑动平均")
    ax[0].set_xlabel("训练回合"); ax[0].set_ylabel("平均奖励")
    ax[0].set_title("W5.4 POMDP 训练收敛"); ax[0].legend(fontsize=8)
    ax[1].bar([0, 1], [drl["eval_mean_objective"],
                       drl["lyapunov_mean_objective"]],
              color=["#534AB7", "#3B6D11"])
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["POMDP", "Lyapunov"])
    ax[1].set_ylabel("平均效用"); ax[1].set_title("两算法对比")
    plt.tight_layout(); plt.savefig(FIG / "w5_06_drl_training.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    raise SystemExit(main())
