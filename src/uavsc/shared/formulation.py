"""W5.1 保障型联合资源分配问题的形式化（约束 C1–C7）。

模型（单时隙）
--------------
**决策变量**（时隙 Δt = 1 s）

::

    连续： φ_k(t) ∈ [0,1]，k ∈ {c,s,t}   业务语义保真度
    整数： n_B(t) ∈ ℤ⁺                    北斗短报文帧数（C7）
    二值： x_i(t) ∈ {0,1}                 通道指派（卫星 / 北斗）

**目标**

::

    max  Σ_k w_k · v_k(φ_k)

其中 v_k 由 W4 映射给出（指令成功率 / 合规达标率 / 任务价值），全为无量纲 [0,1]。

**约束**（C1–C7，编号严格对齐开题报告）

=====  ==============================================================
编号    含义
=====  ==============================================================
C1     P_e^c = 0           指令零语义错误 → φ_c ≥ φ_c^min（硬）
C2     T_c ≤ T_c^max       控制指令端到端时延上限（硬）
C3     Δ_s ≤ 1 s          监管报送间隔上限（GB 46750）→ φ_s ≥ φ_s^min（硬）
C4     T_rec ≤ T_rec^max   失联检测与恢复时间上限（硬）
C5     Σ b_k(φ_k)·Δt ≤ η·r(t)·Δt + n_B·L_B   带宽约束（含北斗净荷）
C6     Σ C_k(φ_k) ≤ C_npu^eff              算力约束（1.0–2.0 TOPS）
C7     Σ_{τ=t−T_w+1}^{t} n_B(τ) ≤ f_max    短报文跨时隙配额（T_w=60 s）
=====  ==============================================================

**松弛策略**：φ_k 连续可微（凸子问题用 scipy 求解）；n_B 与 x_i 必须保持
整数/二值——这是分层求解（5.2）必要性的来源。
"""

from __future__ import annotations

__all__ = [
    "CLASSES",
    "BeidouQuota",
    "ClassSpec",
    "Decision",
    "OptParams",
    "SlotResult",
    "beidou_capacity_bits",
    "beidou_step",
    "bits_of",
    "capacity_bits",
    "constraint_table",
    "cost_of",
    "evaluate",
    "project_feasible",
    "quant_bits",
    "relaxation_strategy",
    "symbol_table",
    "value_of",
]

import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np

from uavsc.shared.distortion_map import (DEFAULT_COEFFICIENTS,
                                          MapCoefficients, command_success,
                                          regulatory_compliance)

CLASSES = ("c", "s", "t")

#: 量化位宽与保真度的映射：φ ∈ [0,1] → 3..16 bit
QUANT_BITS_LO, QUANT_BITS_HI = 3.0, 16.0


@dataclass
class ClassSpec:
    b_s2: float                    # 语义最小充分集码率（φ=1）
    w: float                       # 目标权重
    phi_min: float                 # 硬约束要求的最低保真度
    latency_max_ms: float | None = None
    period_s: float | None = None


@dataclass
class BeidouQuota:
    """北斗短报文配额（C7 的跨时隙形式）。

    逐时隙约束 ``n_B ≤ f_max·Δt/60`` 在 Δt=1 s、f_max=1 帧/min 下给出
    ``n_B ≤ 0.0167``，整数解恒为 0——即北斗永远排不上，与"双通道"的
    建模意图不符。正确形式是**跨时隙窗口**：任意 T_w 秒内至多 f_max 帧。

    实现上用令牌桶等价表达（上限等于 f_max 时，令牌桶与滑动窗口等价，
    但无需保存 T_w 个时隙的历史）：每 ``slot_s`` 补 ``f_max·slot_s/T_w``
    个令牌，令牌数不超过 ``max_frames``。
    """

    frame_bits: int = 14000       # 区域短报文帧长（4.4 节论证的可用帧型）
    window_s: float = 60.0        # 配额窗口
    max_frames: int = 1           # 每窗口帧数上限
    slot_s: float = 1.0

    @property
    def refill_per_slot(self) -> float:
        return self.max_frames * self.slot_s / self.window_s


@dataclass
class OptParams:
    classes: dict[str, ClassSpec]
    tops_tiers: tuple[float, ...] = (1.0, 1.5, 2.0)
    cost: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    eta: float = 0.90
    beidou_max_frames_per_min: float = 1.0
    beidou_frame_bits_global: int = 560
    beidou_frame_bits_region: int = 14000
    slot_s: float = 1.0
    coeffs: MapCoefficients = field(
        default_factory=lambda: DEFAULT_COEFFICIENTS)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OptParams":
        import yaml
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        classes = {}
        for k, v in d["business"].items():
            classes[k] = ClassSpec(
                b_s2=float(v["b_s2"]), w=float(v["w"]),
                phi_min=float(v.get("phi_min", 0.0)),
                latency_max_ms=(float(v["latency_max_ms"])
                                if v.get("latency_max_ms") is not None else None),
                period_s=(float(v["period_s"])
                          if v.get("period_s") is not None else None))
        cost = {k: (float(v["a"]), float(v["g"]), float(v["c0"]))
                for k, v in d["compute"]["cost"].items()}
        # 载入 W4 标定系数（若有），保证 C1/C2 门限与映射一致
        coeffs = DEFAULT_COEFFICIENTS
        w4 = Path(path).parent / "w4_mapping.json"
        if w4.exists():
            from uavsc.shared.distortion_map import load_coefficients
            coeffs = load_coefficients(w4)
        return cls(
            classes=classes, tops_tiers=tuple(d["compute"]["tops_tiers"]),
            cost=cost, eta=float(d["channel"]["eta"]),
            beidou_max_frames_per_min=float(
                d["beidou"]["max_frames_per_min"]),
            beidou_frame_bits_global=int(d["beidou"]["frame_bits_global"]),
            beidou_frame_bits_region=int(d["beidou"]["frame_bits_region"]),
            slot_s=float(d["scheduling"]["slot_s"]), coeffs=coeffs)


@dataclass
class Decision:
    """单时隙决策。"""

    phi: dict[str, float]              # 各业务保真度
    use_beidou: bool = False           # x: 是否启用北斗兜底

    def as_vector(self) -> np.ndarray:
        return np.array([self.phi[k] for k in CLASSES], dtype=np.float64)


@dataclass
class SlotResult:
    objective: float
    v: dict[str, float]
    b: dict[str, float]
    cost: dict[str, float]
    total_bits: float
    capacity_bits: float
    beidou_bits: float
    total_cost: float
    compute_budget: float
    bandwidth_slack: float
    compute_slack: float
    feasible: bool
    violations: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# 分项函数
# --------------------------------------------------------------------------
def bits_of(p: OptParams, k: str, phi: float) -> float:
    """b_k(φ) = b_s2 · φ。"""
    return p.classes[k].b_s2 * max(0.0, min(1.0, phi))


def cost_of(p: OptParams, k: str, phi: float) -> float:
    """C_k(φ) = c0 + a·φ^g（TOPS）。"""
    a, g, c0 = p.cost[k]
    return c0 + a * max(0.0, phi) ** g


def quant_bits(phi_c: float) -> float:
    return QUANT_BITS_LO + (QUANT_BITS_HI - QUANT_BITS_LO) * max(0.0, min(1.0, phi_c))


def value_of(p: OptParams, k: str, phi: float) -> float:
    """业务价值 v_k(φ)（由 W4 映射给出，无量纲 [0,1]）。"""
    phi = max(0.0, min(1.0, phi))
    if k == "c":
        return command_success(quant_bits=quant_bits(phi), c=p.coeffs)
    if k == "s":
        return regulatory_compliance(loss_prob=1.0 - phi, c=p.coeffs)
    return phi       # t 类：1 − D_task，ρ=φ


def beidou_capacity_bits(quota: BeidouQuota, n_frames: int = 0,
                         demand_bits: float = float("inf")) -> float:
    """北斗一帧可贡献的净荷（bit）。

    ``n_frames`` 为 0 时不贡献容量。帧是定长的，但**承载量按实际需要计**：
    若当前缺口小于帧长，按缺口计，避免高估北斗对容量的贡献。
    """
    if n_frames <= 0:
        return 0.0
    return float(min(quota.frame_bits * n_frames, max(0.0, demand_bits)))


def beidou_step(quota: BeidouQuota, tokens: float, cap_sat: float,
                min_bits: float, backlog_bits: float,
                enabled: bool = True) -> tuple[float, int, float]:
    """推进令牌桶并决定本时隙是否动用一帧（贪心触发）。

    触发条件：令牌足够，**且**"卫星容量低于硬下界需求"或"仍有中断欠账"。

    在线分配器与对照臂共用此判据，避免两处各自实现而导致口径漂移（此前
    离线侧曾因未传帧数而恒取零容量，即属此类）。返回
    ``(更新后的令牌数, 本时隙帧数 0/1, 实际承载 bit)``。
    """
    tokens = min(float(quota.max_frames), float(tokens) + quota.refill_per_slot)
    if not enabled or tokens < 1.0 - 1e-9:
        return tokens, 0, 0.0
    if cap_sat + 1e-9 >= min_bits and backlog_bits <= 1e-9:
        return tokens, 0, 0.0
    need = max(0.0, min_bits - cap_sat) + max(0.0, backlog_bits)
    return tokens - 1.0, 1, float(min(quota.frame_bits, need))


def capacity_bits(p: OptParams, r_bps: float, available: bool = True,
                  use_beidou: bool = False, slot_s: float | None = None,
                  n_frames: int = 0, quota: BeidouQuota | None = None,
                  demand_bits: float = float("inf")
                  ) -> tuple[float, float]:
    """(卫星容量 bit, 北斗净荷 bit)。链路不可用时卫星容量为 0。

    两种北斗口径并存，供平滑迁移：

    * ``n_frames > 0`` 且给定 ``quota``：按**帧数**计入（推荐，与 C7 的
      窗口约束自洽）；
    * 否则退回旧的"按频次连续化"口径，仅供历史脚本复现。
    """
    dt = slot_s if slot_s is not None else p.slot_s
    sat = p.eta * max(0.0, r_bps) * dt if available else 0.0
    beidou = 0.0
    if n_frames > 0:
        q = quota or BeidouQuota(frame_bits=p.beidou_frame_bits_region,
                                 slot_s=dt)
        beidou = beidou_capacity_bits(q, n_frames, demand_bits)
    elif use_beidou:
        n_frac = p.beidou_max_frames_per_min * dt / 60.0   # 可小数累积
        beidou = n_frac * p.beidou_frame_bits_global
    return sat, beidou


def project_feasible(p: OptParams, phi: dict[str, float], cap_bits: float,
                     tops: float) -> np.ndarray:
    """把 φ 沿硬下界方向收缩到可行域（保证 C5/C6 不被数值求解器越界）。

    返回长度 3 的 ``np.ndarray``（顺序同 :data:`CLASSES`）。若连下界都不可行
    （如中断期 cap=0），则返回下界（调用方据 :func:`evaluate` 判其不可行）。
    """
    lo = np.array([p.classes[k].phi_min for k in CLASSES], dtype=np.float64)
    x = np.array([phi[k] for k in CLASSES], dtype=np.float64)
    x = np.maximum(x, lo)

    def violate(xs: np.ndarray) -> bool:
        bits = sum(bits_of(p, k, float(xs[i])) for i, k in enumerate(CLASSES))
        cost = sum(cost_of(p, k, float(xs[i])) for i, k in enumerate(CLASSES))
        return bits > cap_bits + 1e-9 or cost > tops + 1e-9

    if not violate(x):
        return x
    a, b = 0.0, 1.0            # 二分收缩系数 s：x_s = lo + s·(x−lo)
    for _ in range(60):
        s = 0.5 * (a + b)
        xs = lo + s * (x - lo)
        if violate(xs):
            b = s
        else:
            a = s
    return lo + a * (x - lo)


def evaluate(p: OptParams, dec: Decision, r_bps: float,
             available: bool = True, compute_tops: float = 1.5,
             slot_s: float | None = None, n_b: int = 0,
             beidou_used_in_window: int = 0,
             quota: BeidouQuota | None = None,
             demand_bits: float = float("inf")) -> SlotResult:
    """求值一个决策：目标、约束松弛、可行性。

    ``n_b`` 为本时隙启用的北斗帧数（0/1），``beidou_used_in_window`` 为
    当前窗口内已用帧数（决策前），二者之和受 C7 的窗口配额约束。
    """
    v = {k: value_of(p, k, dec.phi[k]) for k in CLASSES}
    b = {k: bits_of(p, k, dec.phi[k]) for k in CLASSES}
    cost = {k: cost_of(p, k, dec.phi[k]) for k in CLASSES}
    total_bits = float(sum(b.values()))
    total_cost = float(sum(cost.values()))
    sat, beidou = capacity_bits(p, r_bps, available, dec.use_beidou, slot_s,
                                n_frames=n_b, quota=quota,
                                demand_bits=demand_bits)
    cap = sat + beidou
    objective = float(sum(p.classes[k].w * v[k] for k in CLASSES))
    # 边界处（最优解恰好贴约束）用相对容差，避免浮点舍入把等号判成越界
    tol_cap = 1e-6 * max(cap, 1.0)
    tol_tops = 1e-6 * max(compute_tops, 1.0)

    violations: list[str] = []
    # C1：指令零语义错误
    if v["c"] < 1.0 - 1e-9:
        violations.append("C1:P_e^c>0")
    # C3：监管报送间隔达标（GB 46750，≤1 s）
    if v["s"] < 0.85 - 1e-9:
        violations.append("C3:reporting")
    # C5：带宽
    if total_bits > cap + tol_cap:
        violations.append("C5:bandwidth")
    # C6：算力
    if total_cost > compute_tops + tol_tops:
        violations.append("C6:compute")
    # C7：短报文跨时隙配额（窗口内累计帧数不超过 f_max）
    q = quota or BeidouQuota(frame_bits=p.beidou_frame_bits_region,
                             window_s=60.0,
                             max_frames=int(round(
                                 p.beidou_max_frames_per_min)),
                             slot_s=(slot_s or p.slot_s))
    if n_b > 0 or beidou_used_in_window > 0:
        if beidou_used_in_window + n_b > q.max_frames + 1e-9:
            violations.append("C7:beidou_window")
        if n_b > 1:
            violations.append("C7:beidou_atomicity")

    return SlotResult(
        objective=objective, v=v, b=b, cost=cost, total_bits=total_bits,
        capacity_bits=cap, beidou_bits=beidou, total_cost=total_cost,
        compute_budget=compute_tops, bandwidth_slack=cap - total_bits,
        compute_slack=compute_tops - total_cost,
        feasible=not violations, violations=violations)


# --------------------------------------------------------------------------
# 形式化说明（供报告直接取用）
# --------------------------------------------------------------------------
def constraint_table() -> list[dict]:
    """C1–C7 约束表。"""
    return [
        {"id": "C1", "expr": "P_e^c(φ_c) = 0",
         "type": "硬", "var": "φ_c", "source": "报告 C1；W4 command_error"},
        {"id": "C2", "expr": "T_c ≤ T_c^max (500 ms)", "type": "硬",
         "var": "通道/时延", "source": "报告 C2；W4 recovery_latency"},
        {"id": "C3", "expr": "Δ_s ≤ 1 s → 合规达标率(φ_s) ≥ 0.85", "type": "硬",
         "var": "φ_s", "source": "报告 C3；GB 46750 1 Hz"},
        {"id": "C4", "expr": "T_rec ≤ T_rec^max", "type": "硬",
         "var": "通道/补发", "source": "报告 C4；W5.5 三层响应"},
        {"id": "C5", "expr": "Σ b_k(φ_k)·Δt ≤ η·r(t)·Δt + n_B·L_B",
         "type": "硬", "var": "φ, n_B", "source": "报告 C5；W2 r(t)"},
        {"id": "C6", "expr": "Σ C_k(φ_k) ≤ C_npu^eff", "type": "硬",
         "var": "φ", "source": "报告 C6；1.0–2.0 TOPS"},
        {"id": "C7", "expr": "Σ_{τ=t−T_w+1}^{t} n_B(τ) ≤ f_max；n_B ∈{0,1}；L_B ≤ 14000/560 bit",
         "type": "硬", "var": "n_B", "source": "报告 C7；北斗短报文协议"},
    ]


def symbol_table() -> list[dict]:
    """符号表。"""
    return [
        {"符号": "φ_k(t)", "类型": "连续 ∈[0,1]",
         "含义": "业务 k 的语义保真度（1=最小充分集完整）"},
        {"符号": "n_B(t)", "类型": "非负整数 {0,1}",
         "含义": "北斗短报文帧数（C7 窗口配额）"},
        {"符号": "x_i(t)", "类型": "0/1", "含义": "通道指派（卫星/北斗）"},
        {"符号": "b_k(φ_k)", "类型": "bit/slot",
         "含义": "业务码率 = b_s2_k·φ_k（Δt=1 s）"},
        {"符号": "C_k(φ_k)", "类型": "TOPS",
         "含义": "端侧算力代价 = c0+a·φ^g"},
        {"符号": "v_k(φ_k)", "类型": "无量纲 [0,1]",
         "含义": "业务价值（W4 映射）"},
        {"符号": "w_k", "类型": "无量纲",
         "含义": "业务权重（归一化，Σw=1）"},
        {"符号": "r(t), a(t)", "类型": "bps / 0-1",
         "含义": "W2 冻结的链路档位与可用性"},
        {"符号": "η", "类型": "无量纲", "含义": "链路效率（容量折算系数，取 0.90）"},
        {"符号": "L_B", "类型": "bit", "含义": "北斗帧长（区域 14 000 / 全球 560）"},
        {"符号": "f_max, T_w", "类型": "帧 / s",
         "含义": "单窗口帧数上限与窗口长度（1 帧 / 60 s）"},
        {"符号": "T_c^max, T_rec^max", "类型": "s",
         "含义": "指令时延上限 0.5 s；失联恢复上限 5 s"},
        {"符号": "Δ_s", "类型": "无量纲 [0,1]",
         "含义": "监管报送间隔达标率（间隔 ≤ 1 s 的时隙占比）"},
    ]


def relaxation_strategy() -> dict:
    """松弛策略与分层求解必要性论证。"""
    return {
        "continuous": {
            "φ_k": "在 [0,1] 上连续可微；目标对 φ 单调不减，约束为凸（φ^g, g>1），"
                   "故子问题可用 scipy 局部/全局求解",
        },
        "integer": {
            "n_B(t)": "帧数必须整数（帧的原子性），单时隙取值域为 {0,1}；"
                      "C7 是跨时隙窗口配额，把相邻时隙耦合起来，不能逐时隙"
                      "独立求解——这是必须分层（外层枚举整数决策、内层解"
                      "连续子问题）的结构性原因",
            "x_i(t)": "通道指派为 0/1，松弛到 [0,1] 会得到'一半走北斗'的"
                      "不可实现解",
        },
        "why_hierarchical": (
            "混合整数骨架小（x 2 值、n_B 上界极小），但连续子问题需要非线性求解。"
            "分层：外层枚举 0/1 指派（≤2^k），内层对每个指派解连续凸子问题——"
            "把指数枚举限制在极小的整数域内，避免联合 MINLP 求解器的高开销。"),
    }
