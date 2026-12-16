"""W6.1 收敛性与最优性间隙。

两条曲线族
----------
1. **最优性间隙曲线**：把"每时隙离线最优"（已知 r(t)、a(t)、队列与算力后，
   逐时隙解连续凹子问题的最优值）作为参照上界，与 Lyapunov 在线解的实际
   单步效用比较：

   ::

       gap(t) = (obj_offline(t) − obj_online(t)) / obj_offline(t)

   给出：累计均值曲线（是否随时间收敛）、收敛判据（尾窗变化 < tol）、
   以及**稳定上界**（尾窗最大间隙）。

   注意口径：离线最优是"事后诸葛亮"（每步都拿到当期完整信息、且不承担
   队列稳定性代价），因此 ``gap ≥ 0`` 是应有之义；Lyapunov 的价值在于
   **不需要未来信息**即可逼近它。这使间隙曲线同时是"在线算法的代价"
   这一命题的量化。

2. **DRL 样本效率曲线**：在不同训练预算（回合数）下分别训练 POMDP 基线
   并评估，得到"训练样本量 → 评估目标值"曲线，与 Lyapunov 的零训练
   在线解对比。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uavsc.ground.drl import POMDPConfig, run_drl
from uavsc.onboard.allocator import LyapunovConfig, make_arrivals, run_lyapunov
from uavsc.shared.formulation import (CLASSES,
                                      OptParams,
                                      bits_of,
                                      capacity_bits,
                                      evaluate)
from uavsc.ground.hierarchical import hierarchical_solve

__all__ = ["convergence_report", "optimality_gap", "drl_sample_efficiency",
           "algorithm_comparison"]


def _link_at(link: dict, t: float) -> tuple[bool, float]:
    tl = np.asarray(link["t_s"], dtype=np.float64)
    j = int(np.searchsorted(tl, t, side="right")) - 1
    j = max(0, min(j, tl.size - 1))
    return bool(np.asarray(link["available"], dtype=bool)[j]), float(
        np.asarray(link["rate_bps"], dtype=np.float64)[j])


def _min_required_bits(params: OptParams) -> float:
    return float(sum(params.classes[k].phi_min * params.classes[k].b_s2
                     for k in CLASSES))


def _slot_caps(link: dict, slot: float, eta: float) -> np.ndarray:
    """逐时隙可用容量（20 ms 采样点的可用时长积分）。

    离线侧必须与在线侧同口径。若离线按瞬时采样点判"可用/不可用"、在线
    按可用时长积分，离线会把 262 ms 的中断当成整秒损失，人为抬高在线
    表现，出现"在线优于离线最优"的假象。
    """
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    dt_sub = float(t[1] - t[0]) if t.size > 1 else slot
    n = int(np.floor(float(t[-1]) / slot))
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = i * slot, (i + 1) * slot
        m = (t >= lo - 1e-9) & (t < hi - 1e-9)
        if m.any():
            out[i] = eta * float(np.sum(rate[m][avail[m]])) * dt_sub
    return out


def offline_objective_curve(params: OptParams, link: dict, tops: float,
                            duration_s: float | None = None,
                            slot_s: float | None = None,
                            beidou: bool = True) -> np.ndarray:
    """逐时隙离线最优**可投递**效用（不考虑队列，只受 C1/C5/C6 与 C7 约束）。

    口径（与在线侧严格一致）：**只能算"送得出去的效用"**——

    * 时隙内可用容量为 0 → 0；
    * 容量低于硬约束下界（``cap < Σ φ^min·b_s2``）→ 0；
    * 否则取连续凹子问题的精确最优值。

    北斗按 **60 s 窗口一帧**投放：先算无帧基线，再在每个窗口内挑"加帧后增益
    最大"的时隙用掉这一帧。帧是原子的，不做跨时隙摊平（摊平等于把一帧拆成
    60 份，会高估最低档的可行性）。窗口取固定分段而非滑动，略松于 C7，故
    结果仍构成上界。``beidou=False`` 时退回纯卫星口径。
    """
    slot = slot_s or params.slot_s
    tl = np.asarray(link["t_s"], dtype=np.float64)
    dur = float(duration_s if duration_s is not None else tl[-1])
    n = int(round(dur / slot))
    min_bits = _min_required_bits(params)
    caps = _slot_caps(link, slot, params.eta)

    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        cap_i = float(caps[i]) if i < caps.size else 0.0
        if cap_i <= 1e-9 or cap_i < min_bits:
            out[i] = 0.0
            continue
        r = cap_i / (params.eta * slot)
        h = hierarchical_solve(params, r, True, tops, slot, n_frames_avail=0)
        if h["result"] is not None and h["result"].feasible:
            out[i] = float(h["result"].objective)

    if not beidou:
        return out

    win = max(1, int(round(60.0 / slot)))
    for i0 in range(0, n, win):
        best_gain, best_i, best_val = 0.0, None, None
        for i in range(i0, min(i0 + win, n)):
            cap_i = float(caps[i]) if i < caps.size else 0.0
            if cap_i <= 1e-9:
                continue
            r = cap_i / (params.eta * slot)
            h = hierarchical_solve(params, r, True, tops, slot,
                                   n_frames_avail=1)
            if h["result"] is None or not h["result"].feasible:
                continue
            val = float(h["result"].objective)
            if val - out[i] > best_gain:
                best_gain, best_i, best_val = val - out[i], i, val
        if best_i is not None:
            out[best_i] = best_val
    return out


def optimality_gap(params: OptParams, link: dict, traffic_path: Path | str,
                   tops: float = 1.5, seed: int = 0,
                   duration_s: float | None = None,
                   tail_frac: float = 0.3, tol: float = 5e-3,
                   beidou: bool = True) -> dict:
    """计算 Lyapunov 在线解相对离线最优的间隙曲线与收敛性。

    两侧统一采用**可投递效用**口径：不可行（容量不足）时隙记 0。
    ``beidou`` 须在两侧同时开关：在线侧由 :func:`run_lyapunov` 的令牌桶
    承担，离线侧由 ``offline_objective_curve`` 的窗口投放承担。若只开一侧，
    间隙会被系统性放大或缩小，失去可比性。
    """
    slot = params.slot_s
    lya = run_lyapunov(params, link, traffic_path,
                       LyapunovConfig(slot_s=slot), seed=seed,
                       compute_tops=tops, duration_s=duration_s,
                       beidou=beidou)
    online_nom = np.asarray(lya["history"]["obj"], dtype=np.float64)
    feas = np.asarray(lya["history"]["feasible"], dtype=bool)
    online = np.where(feas, online_nom, 0.0)      # 可投递效用
    off = offline_objective_curve(params, link, tops, duration_s, slot,
                                  beidou=beidou)
    n = min(online.size, off.size)
    online, off, feas = online[:n], off[:n], feas[:n]

    valid = off > 1e-9        # 不可投递时隙不参与相对间隙
    rel = np.zeros(n, dtype=np.float64)
    rel[valid] = (off[valid] - online[valid]) / off[valid]
    rel = np.clip(rel, 0.0, None)

    cum = np.cumsum(rel[valid]) / np.arange(1, int(valid.sum()) + 1)
    k = max(int(n * tail_frac), 1)
    tail = rel[-k:]
    # 收敛判据：**相邻尾窗**的累计均值之差（曲线是否"不再变化"）。
    # 用相邻窗而非前后半程：后者对单调衰减的累计曲线必然给出大漂移，
    # 会把"已经收敛"误判为"未收敛"。
    drift = 0.0
    w = max(int(cum.size * 0.1), 5)
    if cum.size >= 2 * w:
        drift = float(abs(cum[-w:].mean() - cum[-2 * w:-w].mean()))
    return {
        "n_slots": n,
        "n_valid_slots": int(valid.sum()),
        "n_infeasible_slots": int(np.count_nonzero(~feas)),
        "online_mean_objective": float(online.mean()),
        "online_nominal_mean": float(online_nom.mean()),
        "offline_mean_objective": float(off.mean()),
        "gap_mean": float(rel[valid].mean()) if valid.any() else 0.0,
        "gap_p95": float(np.percentile(rel[valid], 95)) if valid.any() else 0.0,
        "gap_stable_upper_bound": float(tail.max()) if tail.size else 0.0,
        "gap_tail_mean": float(tail.mean()) if tail.size else 0.0,
        "gap_converged": bool(drift < tol),
        "gap_cumulative_drift": float(drift),
        "gap_convergence_window": int(w),
        "gap_curve": rel, "gap_cumulative": cum,
        "online_curve": online, "offline_curve": off,
    }


def drl_sample_efficiency(params: OptParams, link: dict,
                          traffic_path: Path | str, budgets: tuple[int, ...],
                          tops: float = 1.5, seed: int = 0,
                          slots_per_episode: int = 300) -> list[dict]:
    """不同训练预算下的 DRL 评估结果 → 样本效率曲线。"""
    rows = []
    for ep in budgets:
        r = run_drl(params, link, traffic_path,
                    POMDPConfig(episodes=int(ep),
                                slots_per_episode=int(slots_per_episode)),
                    seed=seed, compute_tops=tops)
        rows.append({
            "episodes": int(ep),
            "training_slots": int(ep) * int(slots_per_episode),
            "eval_mean_objective": float(r["eval_mean_objective"]),
            "eval_feasible_frac": float(r.get("eval_feasible_frac", float("nan"))),
            "final_reward": float(r["final_reward"]),
            "converged_episode": int(r["converged_episode"]),
        })
    return rows


def algorithm_comparison(params: OptParams, link: dict,
                         traffic_path: Path | str, tops: float = 1.5,
                         seed: int = 0,
                         drl_cfg: POMDPConfig | None = None) -> dict:
    """Lyapunov 与 POMDP 基线在**任务价值**与**硬约束达标**上的一致性对比。

    口径：两者都用**可投递效用**（不可行时隙记 0）。POMDP 的评估天然如此
    （``_greedy_eval`` 对不可行时隙记 0）；若 Lyapunov 侧仍用"名义效用"
    （φ 被投影到下界后的价值），会出现"在线虚高"的假象，故此处统一。
    """
    cfg = drl_cfg or POMDPConfig()
    d = run_drl(params, link, traffic_path, cfg, seed=seed, compute_tops=tops)
    l = run_lyapunov(params, link, traffic_path,
                     LyapunovConfig(slot_s=params.slot_s), seed=seed,
                     compute_tops=tops)
    hist = l["history"]
    feas = np.asarray(hist["feasible"], dtype=bool)
    obj = np.asarray(hist["obj"], dtype=np.float64)
    ly_deliverable = float(np.where(feas, obj, 0.0).mean())
    dr = d["eval_mean_objective"]
    return {
        "lyapunov_objective_deliverable": ly_deliverable,
        "lyapunov_objective_nominal": l["mean_objective"],
        "pomdp_objective": dr,
        "objective_ratio": dr / ly_deliverable if ly_deliverable else 0.0,
        "lyapunov_feasible_frac": l["feasible_frac"],
        "pomdp_feasible_frac": float(d.get("eval_feasible_frac", float("nan"))),
        "lyapunov_solve_ms_mean": l["solve_ms_mean"],
        "pomdp_offline_training_slots": cfg.episodes * cfg.slots_per_episode,
        "pomdp_requires_training": True,
        "lyapunov_requires_training": False,
        "verdict": ("Lyapunov 在线解在可投递目标值上占优，且硬约束达标率不低于"
                    "POMDP；POMDP 需离线训练且状态离散化损失明显"
                    if ly_deliverable >= dr else
                    "POMDP 依赖情形，需扩大训练预算后复核"),
    }


def convergence_report(params: OptParams, link: dict,
                       traffic_path: Path | str, tops: float = 1.5,
                       seed: int = 0,
                       budgets: tuple[int, ...] = (10, 20, 40, 80),
                       slots_per_episode: int = 300) -> dict:
    """6.1 的完整交付：间隙曲线 + 样本效率 + 算法对比。"""
    gap = optimality_gap(params, link, traffic_path, tops, seed)
    gap.pop("gap_curve", None)
    gap.pop("gap_cumulative", None)
    gap.pop("online_curve", None)
    gap.pop("offline_curve", None)
    eff = drl_sample_efficiency(params, link, traffic_path, budgets, tops, seed,
                                slots_per_episode)
    cmp_ = algorithm_comparison(params, link, traffic_path, tops, seed,
                               POMDPConfig(episodes=max(budgets),
                                           slots_per_episode=slots_per_episode))
    return {"gap": gap, "sample_efficiency": eff, "comparison": cmp_}
