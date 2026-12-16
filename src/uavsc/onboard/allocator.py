"""W5.3 Lyapunov 在线分配算法（核心）。

drift-plus-penalty 分解
-----------------------
设 k 业务队列 Q_k(t)（bit）。在线目标是"队列稳定 + 效用最大化"：

::

    min  Δ(Θ(t)) − V·Σ_k w_k v_k(φ(t))

其中漂移 Δ(Θ) ≈ Σ_k Q_k(t)·(A_k(t) − b_k(φ_k))。展开后**单步问题**为

::

    max  Σ_k Q_k(t)·b_k(φ_k) + V·Σ_k w_k v_k(φ_k)
    s.t. 硬约束 C1/C2（φ_k ≥ φ_k^min）、C5（带宽）、C6（算力）

* 第一项 = 服务队列（稳定）；第二项 = V 倍的即时效用（优化目标）；
* V 越大越偏效用、队列越长——经典的 [O(1/V), O(V)] 折衷。

硬约束不被突破
--------------
C1（指令零语义错误）与 C2（监管达标）以 **φ 下界**形式硬编码进单步问题，
在线解**始终满足**；当链路中断导致连下界都不可行时，该时隙标记 infeasible，
交由 5.5 的中断响应处理（不得静默放松 C1/C2）。

时延虚拟队列 Z(t) 用于把"报送间隔 ≤1 s"这类时延约束以罚项形式纳入：
``Z(t+1) = max(0, Z(t) + [Q_s(t) 超阈] − 1)``。
"""

from __future__ import annotations

__all__ = [
    "EVENT_PAYLOAD_BITS",
    "LyapunovAllocator",
    "LyapunovConfig",
    "make_arrivals",
    "run_lyapunov",
]

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from uavsc.shared.formulation import (CLASSES, BeidouQuota, Decision,
                                   OptParams, beidou_step, bits_of,
                                   capacity_bits, cost_of, evaluate,
                                   project_feasible, value_of)

#: 单事件净荷（bit）：c 用 W3 的 MAVLink 帧长，s/t 用 W1 字段估算
EVENT_PAYLOAD_BITS = {"c": 47 * 8, "s": 20 * 8, "t": 8 * 8}


@dataclass
class LyapunovConfig:
    V: float = 6.0
    slot_s: float = 1.0
    queue_ref_bits: float = 2000.0
    reg_delay_ref_s: float = 1.0


def make_arrivals(traffic_path: Path | str, duration_s: float, slot_s: float,
                  seed: int = 0) -> dict[str, np.ndarray]:
    """由 W2 业务流量生成逐时隙到达量（bit）。"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from uavsc.traffic.generator import TrafficConfig, TrafficGenerator
    cfg = TrafficConfig.from_yaml(traffic_path)
    ev = TrafficGenerator(cfg, seed=seed).generate(duration_s)
    n = int(round(duration_s / slot_s))
    edges = np.arange(0.0, duration_s + slot_s, slot_s)
    out = {}
    for k, payload in EVENT_PAYLOAD_BITS.items():
        counts, _ = np.histogram(ev[k], bins=edges)
        counts = counts[:n]
        if counts.size < n:
            counts = np.pad(counts, (0, n - counts.size))
        out[k] = counts.astype(np.float64) * payload
    return out


class LyapunovAllocator:
    """drift-plus-penalty 在线分配器。"""

    def __init__(self, params: OptParams, cfg: LyapunovConfig | None = None
                 ) -> None:
        self.p = params
        self.cfg = cfg or LyapunovConfig()
        self.Q = {k: 0.0 for k in CLASSES}
        self.Z = 0.0
        self.reg_backlog_bits = 0.0

    # ---- 单步在线求解 ---------------------------------------------------
    def step(self, arrivals: dict[str, float], r_bps: float,
             available: bool, compute_tops: float,
             extra_bits: float = 0.0
             ) -> dict:
        """单步决策。

        ``extra_bits`` 为本时隙经北斗补报额外获得的净荷（0 表示不动用）。
        卫星容量仍由 ``r_bps`` 折算，二者相加构成 C5 的可用容量。
        """
        p, cfg = self.p, self.cfg
        t0 = time.perf_counter()
        for k in CLASSES:
            self.Q[k] += arrivals.get(k, 0.0)
        sat, beidou = capacity_bits(p, r_bps, available, False, cfg.slot_s)
        cap = sat + float(extra_bits)
        bounds = [(p.classes[k].phi_min, 1.0) for k in CLASSES]
        Qv = np.array([self.Q[k] for k in CLASSES])

        def neg(x):
            # max Σ Q_k b_k + V Σ w_k v_k  →  min 负值
            serv = float(sum(Qv[i] * bits_of(p, k, x[i])
                             for i, k in enumerate(CLASSES)))
            util = float(sum(p.classes[k].w * value_of(p, k, x[i])
                             for i, k in enumerate(CLASSES)))
            return -(serv + cfg.V * util)

        def band(x):
            return cap - float(sum(bits_of(p, k, x[i])
                                   for i, k in enumerate(CLASSES)))

        def comp(x):
            return compute_tops - float(sum(cost_of(p, k, x[i])
                                            for i, k in enumerate(CLASSES)))

        x0 = np.array([max(b[0], 0.5) for b in bounds])
        res = minimize(neg, x0, method="SLSQP", bounds=bounds,
                       constraints=[{"type": "ineq", "fun": band},
                                    {"type": "ineq", "fun": comp}],
                       options={"maxiter": 120, "ftol": 1e-8})
        phi = np.clip(res.x, 0.0, 1.0)
        phi = project_feasible(
            p, {k: float(phi[i]) for i, k in enumerate(CLASSES)},
            cap, compute_tops)
        dec = Decision(phi={k: float(phi[i]) for i, k in enumerate(CLASSES)},
                       use_beidou=bool(extra_bits > 0.0))
        dt = cfg.slot_s
        avail_eff = cap > 1e-9
        r_eff = cap / (p.eta * dt) if avail_eff else 0.0
        slot = evaluate(p, dec, r_eff, avail_eff, compute_tops, dt)

        feasible = slot.feasible
        if feasible:
            for i, k in enumerate(CLASSES):
                self.Q[k] = max(0.0, self.Q[k] - bits_of(p, k, phi[i]))
        # 不可行：本时隙不服务（交由 recovery 层处理），队列继续积压
        # 时延虚拟队列（s 类监管间隔）
        qmax = p.classes["s"].b_s2 * cfg.reg_delay_ref_s
        self.Z = max(0.0, self.Z + (1.0 if self.Q["s"] > qmax else 0.0) - 1.0)

        return {
            "decision": dec, "slot": slot, "feasible": feasible,
            "objective": slot.objective, "queue": dict(self.Q),
            "solve_time_ms": (time.perf_counter() - t0) * 1e3,
            "r_bps": r_bps, "available": available,
        }


def _slot_capacity(link: dict, slot_s: float, eta: float) -> np.ndarray:
    """逐时隙可用容量（按 20 ms 采样点的可用时长积分）。

    与 ``uavsc.experiment.capacity.slot_capacity_bits`` 同口径。此处内联
    以避免 onboard ← experiment 的循环导入。二元判定（"时隙内任一点
    不可用即整时隙不可用"）会把 139–384 ms 的切换中断放大成整秒损失，
    并因 15 s 周期与 1 s 时隙成整数倍而产生采样别名，故不作默认。
    """
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    dt_sub = float(t[1] - t[0]) if t.size > 1 else slot_s
    n = int(np.floor(float(t[-1]) / slot_s))
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = i * slot_s, (i + 1) * slot_s
        m = (t >= lo - 1e-9) & (t < hi - 1e-9)
        if m.any():
            out[i] = eta * float(np.sum(rate[m][avail[m]])) * dt_sub
    return out


def run_lyapunov(params: OptParams, link: dict, traffic_path: Path | str,
                 cfg: LyapunovConfig | None = None, seed: int = 0,
                 compute_tops: float = 1.5, duration_s: float | None = None,
                 capacity_model: str = "integral", beidou: bool = False,
                 beidou_frame_bits: int | None = None,
                 beidou_window_s: float = 60.0,
                 beidou_max_frames: int | None = None
                 ) -> dict:
    """在冻结 L(t) 上跑 Lyapunov 在线分配，返回历史与统计。

    ``capacity_model``：

    * ``"integral"``（默认）——按时隙内可用时长积分，与 W7 对照实验同口径；
    * ``"binary"``——沿用整时隙可用/不可用二元判定，仅供复现 2026-10 之前
      的历史结果（该口径存在采样别名，会系统性高估中断影响）。

    ``beidou=True`` 时启用北斗补报，判据与对照臂共用 :func:`beidou_step`：
    卫星容量低于硬下界需求或仍有中断欠账时动用一帧。默认关闭，以免改变
    既有纯卫星口径的历史结果。
    """
    cfg = cfg or LyapunovConfig()
    t_link = np.asarray(link["t_s"])
    avail = np.asarray(link["available"], dtype=bool)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    dur = duration_s if duration_s is not None else float(t_link[-1])
    slot = cfg.slot_s
    n = int(round(dur / slot))
    arrivals = make_arrivals(traffic_path, dur, slot, seed)

    cap_seq = (_slot_capacity(link, slot, params.eta)
               if capacity_model == "integral" else None)

    alloc = LyapunovAllocator(params, cfg)
    hist = {"obj": [], "q_c": [], "q_s": [], "q_t": [], "solve_ms": [],
            "feasible": [], "phi_c": [], "phi_s": [], "phi_t": [],
            "r_bps": [], "available": [], "beidou_n": [], "beidou_bits": []}

    # ---- 北斗令牌桶（C7 的跨时隙形式）----------------------------------
    quota = BeidouQuota(
        frame_bits=(beidou_frame_bits if beidou_frame_bits is not None
                    else params.beidou_frame_bits_region),
        window_s=beidou_window_s,
        max_frames=(beidou_max_frames if beidou_max_frames is not None
                    else int(round(params.beidou_max_frames_per_min))),
        slot_s=slot)
    tokens = float(quota.max_frames) if beidou else 0.0
    s_backlog = 0.0
    min_bits = float(sum(bits_of(params, k, params.classes[k].phi_min)
                         for k in CLASSES))
    s_min_bits = float(bits_of(params, "s", params.classes["s"].phi_min))
    n_beidou = 0
    beidou_bits_total = 0.0
    for i in range(n):
        t = i * slot
        if cap_seq is not None:
            cap_i = float(cap_seq[i]) if i < cap_seq.size else 0.0
            a = cap_i > 1e-9
            r = cap_i / (params.eta * slot) if a else 0.0
        else:
            j = int(np.searchsorted(t_link, t, side="right")) - 1
            j = max(0, min(j, t_link.size - 1))
            a = bool(avail[j])
            r = float(rate[j])
        cap_sat = (float(cap_seq[i]) if cap_seq is not None
                   else params.eta * max(0.0, r) * slot)
        tokens, n_b, carried = beidou_step(quota, tokens, cap_sat, min_bits,
                                           s_backlog, enabled=beidou)
        if n_b:
            n_beidou += 1
            beidou_bits_total += carried
        st = alloc.step({k: float(arrivals[k][i]) for k in CLASSES}, r, a,
                        compute_tops, extra_bits=carried)
        if st["feasible"]:
            if carried > 1e-9:
                s_backlog = max(0.0, s_backlog - carried)
        else:
            s_backlog += max(0.0, s_min_bits - cap_sat)
        hist["obj"].append(st["objective"])
        hist["q_c"].append(st["queue"]["c"])
        hist["q_s"].append(st["queue"]["s"])
        hist["q_t"].append(st["queue"]["t"])
        hist["solve_ms"].append(st["solve_time_ms"])
        hist["feasible"].append(st["feasible"])
        hist["phi_c"].append(st["decision"].phi["c"])
        hist["phi_s"].append(st["decision"].phi["s"])
        hist["phi_t"].append(st["decision"].phi["t"])
        hist["r_bps"].append(r)
        hist["available"].append(a)
        hist["beidou_n"].append(n_b)
        hist["beidou_bits"].append(carried)

    ms = np.array(hist["solve_ms"])
    feas = np.array(hist["feasible"])
    return {
        "history": hist,
        "n_slots": n,
        "mean_objective": float(np.mean(hist["obj"])),
        "feasible_frac": float(np.mean(feas)),
        "infeasible_slots": int(np.count_nonzero(~feas)),
        "solve_ms_mean": float(ms.mean()),
        "solve_ms_p99": float(np.percentile(ms, 99)),
        "solve_ms_max": float(ms.max()),
        "beidou_frames": int(n_beidou),
        "beidou_bits": float(beidou_bits_total),
        "mean_queue_bits": {k: float(np.mean([h for h in hist[f"q_{k}"]]))
                            for k in CLASSES},
    }
