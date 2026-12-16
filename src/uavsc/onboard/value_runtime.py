"""W4.3 统一价值尺度 v_k(ρ_k) 与权重（研究内容三目标函数的基础）。

问题：三类业务的价值量纲不同（控制成功率、合规达标率、任务价值），
直接加权是常见错误（量纲不一致）。本模块把它们**统一到无量纲的 [0,1] 价值**：

====================  ==================  ============================
业务 k                价值 v_k             取值
====================  ==================  ============================
c 指令（硬保障）        1 − P_e^c           控制保真度
s 监管（法规硬保障）     合规达标率           报送保真度
t 平台健康（尽力而为）    1 − D_task          任务/平台价值
====================  ==================  ============================

统一后，W5 的目标函数为 ``Σ_k w_k · v_k(ρ_k)``，全为无量纲量，
且每个 v_k ∈ [0,1]，可加、可解释。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from uavsc.shared.distortion_map import (DEFAULT_COEFFICIENTS,
                                          MapCoefficients, command_success,
                                          regulatory_compliance,
                                          task_degradation)

__all__ = ["WeightConfig", "BusinessValueScale", "default_value_scale"]


@dataclass
class WeightConfig:
    """三类业务权重（未归一化，用时自动归一）。"""

    w_c: float = 0.40        # 指令（硬保障）
    w_s: float = 0.40        # 监管（法规硬保障）
    w_t: float = 0.20        # 平台健康（尽力而为）

    def normalized(self) -> "WeightConfig":
        s = self.w_c + self.w_s + self.w_t
        if s <= 0:
            return WeightConfig(1 / 3, 1 / 3, 1 / 3)
        return WeightConfig(self.w_c / s, self.w_s / s, self.w_t / s)

    def as_dict(self) -> dict:
        n = self.normalized()
        return {"c": n.w_c, "s": n.w_s, "t": n.w_t}


class BusinessValueScale:
    """统一价值尺度 v_c / v_s / v_t 与加权总价值。"""

    def __init__(self, coeffs: MapCoefficients | None = None) -> None:
        self.c = coeffs or DEFAULT_COEFFICIENTS

    # ---- 各业务价值 -----------------------------------------------------
    def v_c(self, loss_prob: float = 0.0, quant_bits: float = 0.0,
            offset_m: float = 0.0) -> float:
        """指令价值 = 指令成功率 = 1 − P_e^c。"""
        return command_success(loss_prob, quant_bits, offset_m,
                               c=self.c)

    def v_s(self, loss_prob: float = 0.0) -> float:
        """监管价值 = 报送间隔达标率。"""
        return regulatory_compliance(loss_prob, self.c)

    def v_t(self, offset_m: float = 0.0, rho: float = 1.0) -> float:
        """平台/任务价值 = 1 − D_task。"""
        return 1.0 - task_degradation(offset_m, rho, self.c)

    # ---- 加权总价值 -----------------------------------------------------
    def total(self, *, loss_prob: float = 0.0, quant_bits: float = 0.0,
              offset_m: float = 0.0, rho: float = 1.0,
              weights: WeightConfig | None = None) -> float:
        w = (weights or WeightConfig()).normalized()
        return (w.w_c * self.v_c(loss_prob, quant_bits, offset_m)
                + w.w_s * self.v_s(loss_prob)
                + w.w_t * self.v_t(offset_m, rho))

    def breakdown(self, *, loss_prob: float = 0.0, quant_bits: float = 0.0,
                  offset_m: float = 0.0, rho: float = 1.0,
                  weights: WeightConfig | None = None) -> dict:
        w = (weights or WeightConfig()).normalized()
        return {
            "v_c": self.v_c(loss_prob, quant_bits, offset_m),
            "v_s": self.v_s(loss_prob),
            "v_t": self.v_t(offset_m, rho),
            "weights": w.as_dict(),
            "total": self.total(loss_prob=loss_prob, quant_bits=quant_bits,
                                offset_m=offset_m, rho=rho, weights=w),
        }

    # ---- 量纲一致性检查 -------------------------------------------------
    def dimensional_check(self, samples: list[dict] | None = None) -> dict:
        """检查三类 v_k 是否同量纲（均为无量纲 [0,1]）且权重归一。"""
        samples = samples or [
            {"loss_prob": 0.0, "quant_bits": 0.0, "offset_m": 0.0, "rho": 1.0},
            {"loss_prob": 0.15, "quant_bits": 6, "offset_m": 100.0, "rho": 0.8},
            {"loss_prob": 0.30, "quant_bits": 4, "offset_m": 300.0, "rho": 0.5},
        ]
        rows = []
        for s in samples:
            b = self.breakdown(**s)
            rows.append(b)
        all_ok = all(0.0 <= b[k] <= 1.0 for b in rows
                     for k in ("v_c", "v_s", "v_t", "total"))
        w = WeightConfig().normalized()
        wsum = w.w_c + w.w_s + w.w_t
        return {
            "unit": "dimensionless ∈ [0,1]",
            "all_values_in_range": bool(all_ok),
            "weights_sum": float(wsum),
            "weights_normalized": abs(wsum - 1.0) < 1e-9,
            "samples": rows,
        }

    # ---- 权重敏感性 -----------------------------------------------------
    def weight_sensitivity(self, *, loss_prob: float = 0.15,
                           quant_bits: float = 6.0, offset_m: float = 100.0,
                           rho: float = 0.8) -> dict:
        """权重在标称值 ±50% 内变化对总价值的影响（结论稳健性）。"""
        base = WeightConfig()
        out = {}
        for name in ("c", "s", "t"):
            for mult in (0.5, 1.5):
                w = replace(base)
                setattr(w, f"w_{name}", getattr(base, f"w_{name}") * mult)
                out[f"w_{name}×{mult}"] = self.total(
                    loss_prob=loss_prob, quant_bits=quant_bits,
                    offset_m=offset_m, rho=rho, weights=w)
        vals = list(out.values())
        base_total = self.total(loss_prob=loss_prob, quant_bits=quant_bits,
                                offset_m=offset_m, rho=rho)
        return {
            "base_total": base_total,
            "variants": out,
            "max_abs_dev": float(max(abs(v - base_total) for v in vals)),
            "robust": bool(max(abs(v - base_total) for v in vals) < 0.1),
        }


def default_value_scale(coeffs: MapCoefficients | None = None
                        ) -> BusinessValueScale:
    return BusinessValueScale(coeffs)
