"""补充对照臂：罚函数版分配与逐类独立配额（W7 扩展）。

两个臂与 ``allocator.LyapunovAllocator`` 共用同一目标结构，差别只在
硬约束的进入方式，因此可用于"同口径分配机制对比"：

* :class:`PenaltyAllocator` —— 把 C1/C3 的保真度下界与 C5/C6 的资源
  上限写成罚项并入目标函数，**不做可行域投影**。这是 Neely 框架与多数
  跟随工作的标准做法，作为本文"硬约束进可行域"的直接对照。
* :func:`waterfill_phi` —— 逐类均分配额、类内按容量注水，不引入跨业务
  协调，用于检验联合决策相对于独立配额的价值。

两个实现均不修改 ``uavsc.onboard.allocator`` 的主路径。
"""

from __future__ import annotations

__all__ = ["PenaltyAllocator", "waterfill_phi", "PenaltyConfig"]

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from uavsc.shared.formulation import (CLASSES, Decision, OptParams, bits_of,
                                      capacity_bits, cost_of, evaluate,
                                      value_of)

from uavsc.onboard.allocator import LyapunovConfig


@dataclass
class PenaltyConfig(LyapunovConfig):
    """在 Lyapunov 配置上加罚项权重。"""

    lam: float = 20.0


class PenaltyAllocator:
    """罚函数版 drift-plus-penalty 分配器（不做可行域投影）。

    与 :class:`~uavsc.onboard.allocator.LyapunovAllocator` 的差别仅一处：
    单步解求完后**不调用** ``project_feasible``，硬约束改以罚项计入目标。
    因此该臂在容量趋紧时会主动用硬约束换取效用，违例与否由
    :func:`~uavsc.shared.formulation.evaluate` 事后判定。
    """

    def __init__(self, params: OptParams, cfg: PenaltyConfig | None = None
                 ) -> None:
        self.p = params
        self.cfg = cfg or PenaltyConfig()
        self.Q = {k: 0.0 for k in CLASSES}
        self.Z = 0.0

    # ---- 连续化违规量 ---------------------------------------------------
    def _violation(self, x: np.ndarray, cap: float, tops: float) -> float:
        """把离散的约束违反折算为连续罚项，各项归一化到 O(1)。"""
        p = self.p
        v = 0.0
        for i, k in enumerate(CLASSES):
            # 保真度低于硬下界的部分（C1/C3 的代数等价形式）
            v += max(0.0, p.classes[k].phi_min - float(x[i]))
        bits = float(sum(bits_of(p, k, float(x[i]))
                         for i, k in enumerate(CLASSES)))
        cost = float(sum(cost_of(p, k, float(x[i]))
                         for i, k in enumerate(CLASSES)))
        if cap > 1e-9:
            v += max(0.0, (bits - cap) / cap)
        elif bits > 1e-9:
            v += 1.0                      # 中断期仍安排发送：整项罚满
        v += max(0.0, (cost - tops) / max(tops, 1e-9))
        return v

    def step(self, arrivals: dict[str, float], r_bps: float,
             available: bool, compute_tops: float,
             extra_bits: float = 0.0) -> dict:
        p, cfg = self.p, self.cfg
        t0 = time.perf_counter()
        for k in CLASSES:
            self.Q[k] += arrivals.get(k, 0.0)

        sat, beidou = capacity_bits(p, r_bps, available, False, cfg.slot_s)
        cap = sat + beidou + float(extra_bits)
        # 关键差异：下界取 0 而非 phi_min，硬约束交给罚项
        bounds = [(0.0, 1.0) for _ in CLASSES]
        Qv = np.array([self.Q[k] for k in CLASSES])

        def neg(x):
            # 队列服务项按 queue_ref_bits 归一化，否则 Q·b（bit²）在量级上
            # 完全压过 λ·罚项，求解器会一路超发、把每个时隙都推成不可行。
            serv = float(sum(Qv[i] * bits_of(p, k, float(x[i]))
                             for i, k in enumerate(CLASSES)))
            serv /= max(cfg.queue_ref_bits, 1e-9)
            util = float(sum(p.classes[k].w * value_of(p, k, float(x[i]))
                             for i, k in enumerate(CLASSES)))
            pen = cfg.lam * self._violation(x, cap, compute_tops)
            return -(serv + cfg.V * util) + pen

        x0 = np.full(len(CLASSES), 0.6, dtype=np.float64)
        res = minimize(neg, x0, method="SLSQP", bounds=bounds,
                       options={"maxiter": 120, "ftol": 1e-8})
        phi = np.clip(res.x, 0.0, 1.0)
        dec = Decision(phi={k: float(phi[i]) for i, k in enumerate(CLASSES)},
                       use_beidou=bool(extra_bits > 0.0))
        dt = cfg.slot_s
        avail_eff = cap > 1e-9
        r_eff = cap / (p.eta * dt) if avail_eff else 0.0
        slot = evaluate(p, dec, r_eff, avail_eff, compute_tops, dt)

        if slot.feasible:
            for i, k in enumerate(CLASSES):
                self.Q[k] = max(0.0, self.Q[k] - bits_of(p, k, float(phi[i])))

        return {
            "decision": dec, "slot": slot, "feasible": slot.feasible,
            "objective": slot.objective, "queue": dict(self.Q),
            "solve_time_ms": (time.perf_counter() - t0) * 1e3,
            "r_bps": r_bps, "available": available,
        }


def waterfill_phi(p: OptParams, cap_bits: float, compute_tops: float
                  ) -> dict[str, float]:
    """逐类独立配额 + 注水：先按硬下界保底，再把剩余容量与算力均分。

    该臂代表"无跨业务协调"的工程直觉做法：知道指令与报送不能降，先按
    各自下界保底；剩余资源不区分业务价值，按业务数均分。它不随价值
    调整类间比例，也不做事后可行域投影。
    """
    n = len(CLASSES)
    phi_min = {k: float(p.classes[k].phi_min) for k in CLASSES}
    base_bits = float(sum(bits_of(p, k, phi_min[k]) for k in CLASSES))
    base_cost = float(sum(cost_of(p, k, phi_min[k]) for k in CLASSES))

    # 连保底都放不下：直接按保底输出，由 evaluate 判为不可行
    if cap_bits <= base_bits or compute_tops <= base_cost:
        return dict(phi_min)

    rem_b = (cap_bits - base_bits) / n
    rem_c = (compute_tops - base_cost) / n
    out: dict[str, float] = {}
    for k in CLASSES:
        pm = phi_min[k]
        b1 = p.classes[k].b_s2
        room = 1.0 - pm
        # 容量侧可提升的 φ 增量
        d_cap = (rem_b / b1) if b1 > 1e-9 else room
        # 算力侧可提升的 φ 增量：解 c0 + a·φ^g = cost(pm) + rem_c
        a, g, c0 = p.cost.get(k, (0.0, 1.0, 0.0))
        if a <= 1e-12:
            d_top = room
        else:
            target = cost_of(p, k, pm) + rem_c
            val = max(0.0, (target - c0) / a)
            phi_max = val ** (1.0 / g) if val > 0 else pm
            d_top = max(0.0, phi_max - pm)
        out[k] = float(np.clip(pm + min(room, d_cap, d_top), 0.0, 1.0))
    return out
