"""W5.7 算力—码率—保真度代价模型（约束 C6）。

三边权衡
--------
对每个业务 k，保真度 φ_k 同时牵动三个量：

::

    保真度 φ ↑  →  码率 b_k(φ) ↑（占用信道）
                →  算力 C_k(φ) ↑（占用端侧 NPU）
                →  价值 v_k(φ) ↑（收益）

这就是报告第四章"三边权衡"的可计算形式。本模块提供：
* 单点算力/码率/价值查询；
* 给定算力预算下的**可达保真度上界**；
* **RKNN 实测校正接口**（2027 样机到位后代入，不改代码）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from uavsc.shared.formulation import CLASSES, OptParams, bits_of, cost_of, \
    value_of

__all__ = ["ComputeCostModel"]


@dataclass
class ComputeCostModel:
    """算力—码率—保真度代价模型（含 RKNN 校正接口）。"""

    params: OptParams
    #: RKNN 实测校正系数：{k: {"a": s_a, "g": s_g, "c0": s_c0}}（占位）
    correction: dict = field(default_factory=dict)

    # ---- 校正接口 -------------------------------------------------------
    def with_rknn_correction(self, correction: dict) -> "ComputeCostModel":
        """代入 RKNN 实测校正（缩放 a/g/c0），返回新模型。"""
        return replace(self, correction=dict(correction))

    def _cost_terms(self, k: str) -> tuple[float, float, float]:
        a, g, c0 = self.params.cost[k]
        c = self.correction.get(k, {})
        return a * c.get("a", 1.0), g * c.get("g", 1.0), \
            c0 * c.get("c0", 1.0)

    # ---- 单点查询 -------------------------------------------------------
    def cost(self, k: str, phi: float) -> float:
        a, g, c0 = self._cost_terms(k)
        return c0 + a * max(0.0, phi) ** g

    def bits(self, k: str, phi: float) -> float:
        return bits_of(self.params, k, phi)

    def value(self, k: str, phi: float) -> float:
        return value_of(self.params, k, phi)

    def total_cost(self, phi: dict[str, float]) -> float:
        return float(sum(self.cost(k, phi[k]) for k in CLASSES))

    def total_bits(self, phi: dict[str, float]) -> float:
        return float(sum(self.bits(k, phi[k]) for k in CLASSES))

    # ---- 可达保真度上界 -------------------------------------------------
    def max_fidelity(self, k: str, tops: float,
                     others: dict[str, float] | None = None) -> float:
        """给定算力预算 tops（扣掉 others 占用）下 k 的可达 φ 上界。"""
        others = others or {}
        used = sum(self.cost(o, v) for o, v in others.items() if o != k)
        room = tops - used
        a, g, c0 = self._cost_terms(k)
        if room <= c0:
            return 0.0
        return float(min(1.0, ((room - c0) / a) ** (1.0 / g)))

    def tradeoff_curve(self, k: str, tops: float,
                       others: dict[str, float] | None = None,
                       n: int = 11) -> list[dict]:
        """保真度扫描下的三边权衡曲线（码率 / 算力 / 价值）。"""
        hi = self.max_fidelity(k, tops, others)
        rows = []
        for phi in np.linspace(0.0, hi, n):
            rows.append({"class": k, "phi": float(phi),
                         "bits": self.bits(k, float(phi)),
                         "cost_tops": self.cost(k, float(phi)),
                         "value": self.value(k, float(phi))})
        return rows

    def summary(self, phi: dict[str, float], tops: float) -> dict:
        return {
            "phi": dict(phi),
            "total_bits": self.total_bits(phi),
            "total_cost_tops": self.total_cost(phi),
            "budget_tops": tops,
            "compute_slack": tops - self.total_cost(phi),
            "objective": float(sum(
                self.params.classes[k].w * self.value(k, phi[k])
                for k in CLASSES)),
        }
