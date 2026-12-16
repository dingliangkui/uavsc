"""W4.4 通导耦合映射标定（研究内容一·通导耦合维度）。

注入**定位精度退化**（2–3 m → 10 m）与**授时劣化**（20 ns → ms 级），
测量其对 ``T_rec``、报送合规达标率、时空基准完好性的传递效应，
量化"导航语义退化"的耦合系数。

为什么重要
----------
低空监管的合规判定同时依赖**位置**与**时间**基准：
位置精度不足 → 位置字段不可信；授时劣化 → 报送间隔判定不可信。
两者退化到阈值附近会出现**合规判定翻转**——这是"通导耦合"的可观测证据。

模型
----
在阈值处用 sigmoid 软化，使耦合系数（导数）有限、可用于 W5 的灵敏度分析。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["GnssConfig", "GnssCoupling", "coupling_table",
           "spatiotemporal_integrity_curve"]


@dataclass(frozen=True)
class GnssConfig:
    """通导耦合参数。"""

    pos_tol_m: float = 5.0          # 满足合规的定位精度上限
    timing_tol_ns: float = 1.0e6    # 满足合规的授时精度上限（1 ms）
    soft_pos_m: float = 1.0         # 位置阈值软化尺度
    soft_time_ns: float = 3.0e5     # 时间阈值软化尺度
    #: 授时误差 → 恢复时延的耦合（ms per ms）
    k_time_to_trec: float = 1.0


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class GnssCoupling:
    """通导耦合传递模型。"""

    def __init__(self, cfg: GnssConfig | None = None) -> None:
        self.cfg = cfg or GnssConfig()

    # ---- 单项 -----------------------------------------------------------
    def position_compliance(self, pos_err_m: float) -> float:
        """位置精度退化下的合规判据（1=达标）。"""
        c = self.cfg
        return _sigmoid((c.pos_tol_m - pos_err_m) / c.soft_pos_m)

    def timing_compliance(self, timing_err_ns: float) -> float:
        """授时劣化下的合规判据（1=达标）。"""
        c = self.cfg
        return _sigmoid((c.timing_tol_ns - timing_err_ns) / c.soft_time_ns)

    def spatiotemporal_integrity(self, pos_err_m: float,
                                 timing_err_ns: float) -> float:
        """时空基准完好性 = 位置达标 × 时间达标。"""
        return self.position_compliance(pos_err_m) * self.timing_compliance(
            timing_err_ns)

    def recovery_latency_ms(self, timing_err_ns: float) -> float:
        """授时劣化导致的恢复时延附加量（ms）。"""
        return self.cfg.k_time_to_trec * timing_err_ns * 1e-6

    # ---- 评估 -----------------------------------------------------------
    def evaluate(self, pos_err_m: float, timing_err_ns: float) -> dict:
        return {
            "pos_err_m": pos_err_m,
            "timing_err_ns": timing_err_ns,
            "compliance_position": self.position_compliance(pos_err_m),
            "compliance_timing": self.timing_compliance(timing_err_ns),
            "spatiotemporal_integrity": self.spatiotemporal_integrity(
                pos_err_m, timing_err_ns),
            "logical_position_error_m": pos_err_m,   # 叠加到配准误差
            "trec_penalty_ms": self.recovery_latency_ms(timing_err_ns),
        }

    # ---- 耦合系数（阈值处有限差分）-------------------------------------
    def coupling_coefficients(self) -> dict:
        c = self.cfg
        dp = 0.1 * c.soft_pos_m
        dt = 0.1 * c.soft_time_ns
        # 位置 → 完好性（在位置阈值处，时间达标）
        i1 = self.spatiotemporal_integrity(c.pos_tol_m - dp, 0.0)
        i2 = self.spatiotemporal_integrity(c.pos_tol_m + dp, 0.0)
        k_pos = (i2 - i1) / (2.0 * dp)
        # 时间 → 完好性（在时间阈值处，位置达标）
        j1 = self.spatiotemporal_integrity(0.0, c.timing_tol_ns - dt)
        j2 = self.spatiotemporal_integrity(0.0, c.timing_tol_ns + dt)
        k_time = (j2 - j1) / (2.0 * dt)
        # 时间 → 合规达标率（等价于完整性中的时间项）
        return {
            "k_pos_to_integrity_per_m": float(k_pos),
            "k_timing_to_integrity_per_ns": float(k_time),
            "k_timing_to_trec_ms_per_ms": float(c.k_time_to_trec),
            "pos_threshold_m": float(c.pos_tol_m),
            "timing_threshold_ns": float(c.timing_tol_ns),
        }


def spatiotemporal_integrity_curve(pos_err_m: np.ndarray | list[float],
                                   timing_err_ns: float = 0.0,
                                   cfg: GnssConfig | None = None
                                   ) -> list[dict]:
    """时空基准完好性随定位精度退化的曲线（用于观测合规翻转）。"""
    g = GnssCoupling(cfg)
    return [{"pos_err_m": float(p),
             "integrity": g.spatiotemporal_integrity(float(p), timing_err_ns)}
            for p in np.asarray(pos_err_m, dtype=float)]


def coupling_table(cfg: GnssConfig | None = None) -> list[dict]:
    """通导耦合二维表：定位精度 × 授时（覆盖 2–10 m、20 ns–10 ms）。"""
    g = GnssCoupling(cfg)
    pos = [2.0, 3.0, 5.0, 8.0, 10.0]
    tim = [20.0, 1e3, 1e5, 1e6, 1e7]
    rows = []
    for p in pos:
        for t in tim:
            e = g.evaluate(p, t)
            rows.append({"pos_err_m": p, "timing_err_ns": t,
                         "integrity": e["spatiotemporal_integrity"],
                         "compliance_position": e["compliance_position"],
                         "compliance_timing": e["compliance_timing"]})
    return rows
