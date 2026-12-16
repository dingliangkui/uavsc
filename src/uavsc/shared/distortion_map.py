"""W4.2 失真 → 性能/合规性映射（M2 核心，W5 可直接 import）。

四个映射族
----------
====================  ==================================================
映射                   含义
====================  ==================================================
``command_error``     P_e^c(ε) —— 指令语义错误概率（C1 要求 P_e^c=0）
``recovery_latency``  T_rec(ε) —— 报送恢复/到达时延（含 HARQ）
``regulatory_loss``   Δ_s(ε) —— 监管合规性损失 = 1 − 达标率
``task_degradation``  D_task(ρ) —— 任务价值退化
====================  ==================================================

**形式选择**：采用**机理式解析式**（非黑箱），系数由 W4.1 扫描数据标定
（:func:`fit_coefficients`）。这满足纪律二（"映射函数必须是解析式或可快速查表"）。

指令误差的合成
--------------
四类失真对指令语义的作用近似独立，故按互补事件合成：

    P_e^c = 1 − (1−p_quant)(1−p_offset)(1−p_loss)

其中 量化/语义偏移 是**不可由重传恢复**的（结构性），丢包是**可恢复**的
（W3 实测：30% 丢包下指令成功率仍 1.00）。这一区别必须保留在映射里，
否则 W5 的分配算法会把"可重传的丢包"与"不可恢复的语义错误"混为一谈。
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

__all__ = [
    "MapCoefficients", "DEFAULT_COEFFICIENTS",
    "quant_error_prob", "offset_error_prob", "loss_error_prob",
    "command_error", "command_success", "recovery_latency_ms",
    "loop_period_ms", "regulatory_compliance", "regulatory_loss",
    "task_degradation", "predict", "fit_coefficients",
    "validate", "save_coefficients", "load_coefficients",
]


@dataclass
class MapCoefficients:
    """映射函数的标定系数（默认值即机理先验，可被数据覆盖）。"""

    # 指令语义误差
    quant_b_lo: float = 5.0          # 位宽 ≤ b_lo → 必错
    quant_b_hi: float = 6.667        # 位宽 ≥ b_hi → 无错（线性过渡）
    offset_tol_m: float = 30.0       # 接收端配准容差
    offset_ramp_m: float = 10.0
    loss_tolerable: float = 0.50     # 丢包低于此值不改指令（可重传）
    loss_ramp: float = 0.20
    # 时延 / 闭环周期
    sched_period_ms: float = 100.0
    harq_rtt_ms: float = 200.0
    max_retx: int = 3
    loop_period_base_ms: float = 13349.0
    loop_period_lat_slope: float = 1.0105
    # 监管合规
    compliance_base: float = 0.927
    compliance_loss_slope: float = 0.873
    # 任务价值
    task_tol_m: float = 50.0


DEFAULT_COEFFICIENTS = MapCoefficients()


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _agg(row: dict, base: str) -> float:
    """读取聚合列：兼容 ``base_avg`` / ``base_mean`` / 原始 ``base``。"""
    for suf in ("_avg", "_mean", ""):
        if base + suf in row and row[base + suf] not in ("", None):
            try:
                return float(row[base + suf])
            except (TypeError, ValueError):
                return float("nan")
    return float("nan")


# --------------------------------------------------------------------------
# 分项
# --------------------------------------------------------------------------
def quant_error_prob(bits: float, c: MapCoefficients = DEFAULT_COEFFICIENTS
                     ) -> float:
    """量化位宽导致的指令错误概率（线性 ramp）。``bits<=0`` 表示未启用。"""
    if bits <= 0:
        return 0.0
    lo, hi = c.quant_b_lo, c.quant_b_hi
    if hi <= lo:
        return 0.0
    return _clip01((hi - bits) / (hi - lo))


def offset_error_prob(offset_m: float,
                      c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """语义改写（航点偏移）导致的错误概率。``offset_m<=0`` 表示未启用。"""
    if offset_m <= 0:
        return 0.0
    return _clip01((offset_m - c.offset_tol_m) / c.offset_ramp_m)


def loss_error_prob(loss_prob: float,
                    c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """丢包导致的**不可恢复**指令错误概率（低于可容忍值时为 0）。"""
    return _clip01((loss_prob - c.loss_tolerable) / c.loss_ramp)


# --------------------------------------------------------------------------
# 四个映射族
# --------------------------------------------------------------------------
def command_error(loss_prob: float = 0.0, quant_bits: float = 0.0,
                  offset_m: float = 0.0, latency_ms: float = 0.0,
                  c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """P_e^c(ε) —— 指令语义错误概率 ∈ [0,1]。"""
    p = 1.0 - ((1.0 - quant_error_prob(quant_bits, c))
               * (1.0 - offset_error_prob(offset_m, c))
               * (1.0 - loss_error_prob(loss_prob, c)))
    return _clip01(p)


def command_success(loss_prob: float = 0.0, quant_bits: float = 0.0,
                    offset_m: float = 0.0, latency_ms: float = 0.0,
                    c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """指令成功率 = 1 − P_e^c。"""
    return 1.0 - command_error(loss_prob, quant_bits, offset_m, latency_ms, c)


def recovery_latency_ms(loss_prob: float = 0.0, latency_ms: float = 0.0,
                        c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """T_rec(ε) —— 上行业务到达/恢复时延（ms）。

    = 显式时延（若给定）否则 调度周期 + 期望 HARQ 重传 × RTT。
    """
    if latency_ms > 0:
        return float(latency_ms)
    er = float(sum(loss_prob ** i for i in range(1, c.max_retx + 1)))
    return c.sched_period_ms + er * c.harq_rtt_ms


def loop_period_ms(latency_ms: float = 0.0,
                   c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """闭环周期（发出→确认，ms）随注入时延的线性模型。"""
    return c.loop_period_base_ms + c.loop_period_lat_slope * latency_ms


def regulatory_compliance(loss_prob: float = 0.0,
                          c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """监管报送间隔达标率（GB 46750：≤1 s）。"""
    return _clip01(c.compliance_base - c.compliance_loss_slope * loss_prob)


def regulatory_loss(loss_prob: float = 0.0,
                    c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """Δ_s(ε) —— 合规性损失 = 1 − 达标率。"""
    return 1.0 - regulatory_compliance(loss_prob, c)


def task_degradation(offset_m: float = 0.0, rho: float = 1.0,
                     c: MapCoefficients = DEFAULT_COEFFICIENTS) -> float:
    """D_task(ρ) —— 任务价值退化 ∈ [0,1]。

    * 语义改写（``offset_m``）造成的空间意图偏差；
    * 保真度 ``rho``（1=无损，0=全丢）造成的表征退化。

    两者取和并截断，保持"任一充分大即完全退化"的物理直觉。
    """
    d = offset_m / max(4.0 * c.task_tol_m, 1e-9) + (1.0 - _clip01(rho))
    return _clip01(d)


# --------------------------------------------------------------------------
# 预测 / 标定 / 验证
# --------------------------------------------------------------------------
def predict(kind: str, value: float,
            c: MapCoefficients = DEFAULT_COEFFICIENTS) -> dict:
    """给定扫描点 (失真类型, 取值)，预测关键指标（供 W4 验证与 W5 调用）。"""
    if kind == "loss":
        return {
            "command_success_rate": command_success(loss_prob=value, c=c),
            "report_interval_compliance": regulatory_compliance(value, c),
            "closed_loop_period_ms_mean": loop_period_ms(0.0, c)}
    if kind == "quant":
        return {
            "command_success_rate": command_success(quant_bits=value, c=c),
            "report_interval_compliance": regulatory_compliance(0.0, c),
            "closed_loop_period_ms_mean": loop_period_ms(0.0, c)}
    if kind == "latency":
        return {
            "command_success_rate": 1.0,
            "report_interval_compliance": regulatory_compliance(0.0, c),
            "closed_loop_period_ms_mean": loop_period_ms(value, c)}
    if kind == "offset":
        return {
            "command_success_rate": command_success(offset_m=value, c=c),
            "report_interval_compliance": regulatory_compliance(0.0, c),
            "closed_loop_period_ms_mean": loop_period_ms(0.0, c)}
    raise ValueError(kind)


def fit_coefficients(summary_rows: list[dict]) -> MapCoefficients:
    """从 W4.1 扫描汇总标定系数（最小二乘）。

    ``summary_rows`` 每行含 ``distortion`` / ``value`` / ``*_mean``。
    """
    c = replace(DEFAULT_COEFFICIENTS)

    def rows_of(kind):
        return [r for r in summary_rows if r["distortion"] == kind]

    # ① 量化 ramp：拟合 (b_lo, b_hi) 使 success = 1 − (b_hi−bits)/(b_hi−b_lo)
    q = rows_of("quant")
    if q:
        bits = np.array([float(r["value"]) for r in q])
        succ = np.array([_agg(r, "command_success_rate") for r in q])
        best = (DEFAULT_COEFFICIENTS.quant_b_lo,
                DEFAULT_COEFFICIENTS.quant_b_hi)
        best_err = np.inf
        for lo in np.arange(3.0, 7.01, 0.1):
            for hi in np.arange(lo + 0.5, 9.01, 0.1):
                pred = 1.0 - np.clip((hi - bits) / (hi - lo), 0.0, 1.0)
                err = float(np.sum((pred - succ) ** 2))
                if err < best_err:
                    best_err, best = err, (float(lo), float(hi))
        c.quant_b_lo, c.quant_b_hi = best

    # ② 合规：达标率 = base − slope·loss（线性回归）
    lo_rows = rows_of("loss")
    if lo_rows:
        x = np.array([float(r["value"]) for r in lo_rows])
        y = np.array([_agg(r, "report_interval_compliance")
                      for r in lo_rows])
        a, b = np.polyfit(x, y, 1)       # y = a·x + b
        c.compliance_loss_slope = float(-a)
        c.compliance_base = float(b)

    # ③ 闭环周期：随注入时延线性
    la = rows_of("latency")
    if la:
        x = np.array([float(r["value"]) for r in la])
        y = np.array([_agg(r, "closed_loop_period_ms_mean") for r in la])
        a, b = np.polyfit(x, y, 1)
        c.loop_period_lat_slope = float(a)
        c.loop_period_base_ms = float(b)
    return c


def validate(rows: list[dict], c: MapCoefficients,
             keys: tuple[str, ...] = ("command_success_rate",
                                      "report_interval_compliance")
             ) -> dict:
    """在给定数据行上计算预测相对误差。

    对 ``command_success_rate``（控制性能损失）与
    ``report_interval_compliance``（合规达标率）给出最大/平均相对误差与
    是否 ≤10% 的判定（M2 验收口径）。
    """
    per_key: dict[str, list[float]] = {k: [] for k in keys}
    worst = []
    for r in rows:
        kind, value = r["distortion"], float(r["value"])
        p = predict(kind, value, c)
        for k in keys:
            actual = _agg(r, k)
            pred = float(p[k])
            denom = max(abs(actual), 1e-6)
            rel = abs(pred - actual) / denom
            per_key[k].append(rel)
            worst.append((rel, kind, value, k, actual, pred))
    out: dict = {}
    ok = True
    for k in keys:
        arr = np.array(per_key[k])
        out[f"{k}_max_rel_err"] = float(arr.max())
        out[f"{k}_mean_rel_err"] = float(arr.mean())
        out[f"{k}_within_10pct"] = bool(arr.max() <= 0.10)
        ok = ok and out[f"{k}_within_10pct"]
    worst.sort(reverse=True)
    out["worst"] = worst[:5]
    out["pass"] = ok
    return out


# --------------------------------------------------------------------------
# 持久化
# --------------------------------------------------------------------------
def save_coefficients(c: MapCoefficients, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(c), ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


def load_coefficients(path: str | Path) -> MapCoefficients:
    return MapCoefficients(**json.loads(Path(path).read_text(encoding="utf-8")))
