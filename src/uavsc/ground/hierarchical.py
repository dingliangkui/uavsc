"""W5.2 分层降维求解器。

分层
----
::

    外层：通道指派 x ∈ {0,1}（是否启用北斗兜底）—— 枚举，整数域极小
    内层：保真度 φ ∈ [0,1]^3 —— 连续凸子问题，用 scipy 精确求解

对比基线 ``joint_solve``：不做分解，直接在 (φ, x, n_B) 的**联合网格**上暴力搜索。
分层利用"整数域小 + 连续子问题凸"的结构，把联合搜索的指数开销消掉。
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from uavsc.shared.formulation import (CLASSES, BeidouQuota, Decision,
                                   OptParams, bits_of, capacity_bits, cost_of,
                                   evaluate, project_feasible, value_of)

__all__ = ["HierarchicalSolver", "hierarchical_solve", "joint_solve",
           "continuous_solve"]


def _phi_bounds(p: OptParams) -> list[tuple[float, float]]:
    return [(p.classes[k].phi_min, 1.0) for k in CLASSES]


def _objective_vec(p: OptParams, phi: np.ndarray) -> float:
    return float(sum(p.classes[k].w * value_of(p, k, phi[i])
                     for i, k in enumerate(CLASSES)))


def continuous_solve(p: OptParams, cap_bits: float, tops: float,
                     restarts: int = 1, seed: int = 0, eps_bits: float = 1e-4
                     ) -> tuple[np.ndarray, float, int]:
    """内层连续凸子问题：max Σ w_k v_k(φ) s.t. 带宽/算力/下界。

    目标含微小次项 ``−eps·Σb``，在价值平坦区（如 φ_c 超过 C1 门限后）
    自动压低码率，使解贴近资源边界而非任意停在内点。

    返回 ``(phi*, objective, n_eval)``。
    """
    bounds = _phi_bounds(p)

    def neg_obj(x):
        v = sum(p.classes[k].w * value_of(p, k, x[i])
                for i, k in enumerate(CLASSES))
        b = sum(bits_of(p, k, x[i]) for i, k in enumerate(CLASSES))
        return -(v - eps_bits * b)

    def band_con(x):
        return cap_bits - float(sum(bits_of(p, k, x[i])
                                    for i, k in enumerate(CLASSES)))

    def comp_con(x):
        return tops - float(sum(cost_of(p, k, x[i])
                                for i, k in enumerate(CLASSES)))

    cons = [{"type": "ineq", "fun": band_con},
            {"type": "ineq", "fun": comp_con}]
    rng = np.random.default_rng(seed)
    best_x, best_v, n_eval = None, np.inf, 0
    for r in range(max(1, restarts)):
        x0 = (np.array([b[0] for b in bounds]) if r == 0
              else np.array([rng.uniform(b[0], b[1]) for b in bounds]))
        res = minimize(neg_obj, x0, method="SLSQP", bounds=bounds,
                       constraints=cons, options={"maxiter": 200,
                                                  "ftol": 1e-9})
        n_eval += int(res.nfev)
        if res.fun < best_v:
            best_v, best_x = float(res.fun), np.clip(res.x, 0.0, 1.0)
    # 数值求解器可能略微越界 → 投影回可行域
    best_x = project_feasible(
        p, {k: float(best_x[i]) for i, k in enumerate(CLASSES)},
        cap_bits, tops)
    return best_x, -best_v, n_eval


@dataclass
class HierarchicalSolver:
    """分层求解器。"""

    params: OptParams

    def solve(self, r_bps: float, available: bool = True,
              compute_tops: float = 1.5, slot_s: float | None = None
              ) -> dict:
        return hierarchical_solve(self.params, r_bps, available, compute_tops,
                                  slot_s)


def hierarchical_solve(p: OptParams, r_bps: float, available: bool = True,
                       compute_tops: float = 1.5, slot_s: float | None = None,
                       n_frames_avail: int = 0) -> dict:
    """分层求解：枚举 x → 内层连续求解 → 取最优。

    ``n_frames_avail`` 为本时隙可用的北斗帧数（0 或 1）。北斗帧是原子的，
    只有令牌到位时才进入外层枚举；无令牌时外层退化为单元素集，不做无谓枚举。
    这样 C7 的窗口约束由调用方（窗口调度）承担，求解器本身不跨时隙。
    """
    t0 = time.perf_counter()
    slot = slot_s or p.slot_s
    quota = BeidouQuota(frame_bits=p.beidou_frame_bits_region, window_s=60.0,
                        max_frames=int(round(p.beidou_max_frames_per_min)),
                        slot_s=slot)
    sat, _ = capacity_bits(p, r_bps, available, False, slot)
    best = None
    n_eval = 0
    options = (0, 1) if n_frames_avail > 0 else (0,)
    for n_b in options:
        cap = sat + (float(quota.frame_bits) if n_b else 0.0)
        phi, obj, ne = continuous_solve(p, cap, compute_tops, restarts=1)
        n_eval += ne
        dec = Decision(phi={k: float(phi[i]) for i, k in enumerate(CLASSES)},
                       use_beidou=bool(n_b))
        res = evaluate(p, dec, r_bps, available, compute_tops, slot,
                       n_b=n_b, quota=quota)
        if best is None or res.objective > best["result"].objective:
            best = {"decision": dec, "result": res}
    dt = time.perf_counter() - t0
    return {"decision": best["decision"], "result": best["result"],
            "solve_time_ms": dt * 1e3, "n_eval": n_eval,
            "n_continuous_solves": len(options)}


def joint_solve(p: OptParams, r_bps: float, available: bool = True,
                compute_tops: float = 1.5, slot_s: float | None = None,
                grid: int = 40, n_frames_avail: int = 0) -> dict:
    """联合网格搜索（不做分解，作为耗时/质量对照）。

    与 :func:`hierarchical_solve` 必须解**同一个问题实例**：``n_frames_avail``
    为 0 时两侧都只看卫星容量。此前本函数无条件枚举"用北斗"分支并计入整帧
    14 000 bit，等于给对照多送一条通道，会把联合搜索的目标值抬高约 0.07。
    """
    t0 = time.perf_counter()
    slot = slot_s or p.slot_s
    quota = BeidouQuota(frame_bits=p.beidou_frame_bits_region, window_s=60.0,
                        max_frames=int(round(p.beidou_max_frames_per_min)),
                        slot_s=slot)
    levels = np.linspace(0.0, 1.0, grid)
    best_obj, best_dec, best_res = -np.inf, None, None
    n_eval = 0
    options = ((False, True) if n_frames_avail > 0 else (False,))
    for use_beidou in options:
        n_b = 1 if use_beidou else 0
        for a, b, c in itertools.product(levels, repeat=3):
            phi = {"c": max(a, p.classes["c"].phi_min),
                   "s": max(b, p.classes["s"].phi_min),
                   "t": max(c, p.classes["t"].phi_min)}
            dec = Decision(phi=phi, use_beidou=use_beidou)
            res = evaluate(p, dec, r_bps, available, compute_tops, slot,
                           n_b=n_b, quota=quota)
            n_eval += 1
            if res.feasible and res.objective > best_obj:
                best_obj, best_dec, best_res = res.objective, dec, res
    dt = time.perf_counter() - t0
    return {"decision": best_dec, "result": best_res,
            "solve_time_ms": dt * 1e3, "n_eval": n_eval}
