"""语义最小充分集的可压缩性假设（H1/H2/H3）——形式化定义与可证伪检验。

对应开题报告研究内容一（混合业务语义建模与保真度度量）的**科学问题一**：
"在极窄带条件下，混合业务的可压缩性边界在哪里？"

三个假设的层级关系::

    H1 存在性  ──  存在一个最小充分子集 S*，其语义信息量与全量 X 等价
       |
       +-> H2 稳定性  ──  S* 在不同飞行场景/时刻下保持不变（可离线预配置）
       |
       +-> H3 可计算性  ──  S* 可在 RK3588 算力预算内被端侧在线求出

数学记号（纯文本形式，避免与 Sphinx 数学域耦合）::

    X = {x_k}                全量字段集合
    S* ⊆ X                   最小充分子集
    H(X)                     Shannon 熵，字段符号分布，单位 bit
    Φ(S)                     监管语义判据函数（可判定的充分性）
    ρ(S) = 1 - H(S)/B(S)     可压缩冗余率，B 为理想打包位宽

假设的可证伪性
--------------
每个假设都配一个 ``check_*`` 函数，用真实日志或仿真数据返回
``(成立?, 统计量, 阈值)``。任一假设被推翻即对应技术路线失效，必须回到
W2/W4 重做——这正是"可证伪研究"的落地形式。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---- 监管语义充分性判据Φ（W1.4 交付物中required=True 的字段集合）------
#: 三类业务的监管判据构成——H1 的"语义等价"以此为准。
#: 若 S* 保留了 Φ 的全部输入，则 S* 与 X 在监管意义上等价。
PHI_REQUIRES = {
    "s": ("vehicle_gps_position:lat,lon,alt,fix_type",
          "vehicle_attitude:q[0],q[1],q[2],q[3]",
          "vehicle_status:arming_state,nav_state,failsafe,data_link_lost",
          "battery_status:voltage_v,remaining,warning",
          "vehicle_local_position:z,ref_alt"),
    "c": ("vehicle_command:command,param1..param7",
          "trajectory_setpoint:x,y,z"),
    "t": ("estimator_status:pos_horiz_accuracy,pos_vert_accuracy,"
          "vel_test_ratio,pos_test_ratio,solution_status_flags,health_flags",
          "sensors_status_imu:accel_healthy[0..3],gyro_healthy[0..3]",
          "system_power:voltage5v_v,sensors3v3_valid,brick_valid",
          "esc_status:esc[0].esc_rpm,esc[0].esc_temperature,"
          "esc[0].esc_errorcount,esc[0].esc_state",
          "telemetry_status:rx_message_lost_rate,tx_error_rate_avg",
          "vehicle_land_detected:landed,maybe_landed,in_descend"),
}

#: RK3588 端侧算力预算（NPU 标称 6 TOPS@INT8，按有效 1.5 TOPS 规划）
NPU_BUDGET_TOPS = 1.5

#: C6 判定所用的算力档位：取三档中最不利的 1.0 TOPS 档。
#: 该档通过则 1.5/2.0 档必然通过，故作为可行性下界。
NPU_WORST_TIER_TOPS = 1.0

#: 端侧提炼的最小工作点 φ 配置，也是 C6 算力核算的基准工况。
#: c=0.277（C1 指令轻提炼）、s=0.92（C3 监管门槛）、
#: t=0（t 类不投入提炼算力，只付固定开销 c0）。
#: 该配置算力 = 0.081(c) + 0.648(s) + 0.030(t) = 0.759 TOPS。
PHI_OPERATING = {"c": 0.277, "s": 0.92, "t": 0.0}

#: 单次语义提炼的延迟预算（须小于最低档 400 bps 的最大帧时长）
FUSION_LATENCY_BUDGET_MS = 250.0


@dataclass
class HypothesisResult:
    """单个假设的检验结果。"""

    hid: str
    statement: str
    holds: bool
    statistic: float
    threshold: float
    detail: str = ""
    pairs: list = field(default_factory=list)   # 逐对诊断（H2 用）

    def __str__(self) -> str:
        mark = "成立" if self.holds else "**不成立**"
        return (f"[{self.hid}] {self.statement}\n"
                f"     统计量 ={self.statistic:.4g}，阈值 ={self.threshold:.4g}"
                f"  →  {mark}\n"
            + (f"     {self.detail}\n" if self.detail else ""))


# =========================================================================
# H1 存在性：最小充分子集存在且显著压缩
# =========================================================================
H1_STATEMENT = (
    "存在最小充分子集 S*⊆X，使 Φ(S*) = Φ(X)（监管语义无损），"
    "且其可压缩冗余率 ρ(S*) ≥ ρ₀，即压缩收益显著"
)

H1_RHO_THRESHOLD = 0.30   #: 冗余率下限：低于 0.3 说明压缩无实质收益


def check_h1(rho_per_topic: dict[str, float],
             rho_threshold: float = H1_RHO_THRESHOLD,
             require_all: bool = True) -> HypothesisResult:
    """检验 H1。

    Parameters
    ----------
    rho_per_topic:
        各"最小充分 topic"的实测可压缩冗余率ρ = 1 - H(S)/B(S)。
        由 :mod:`scripts.feature_stats` 产出。
    require_all:
        True 时要求**所有** topic 都达标；False 时按均值判定。
    """
    if not rho_per_topic:
        return HypothesisResult("H1", H1_STATEMENT, False, 0.0, rho_threshold,
                                "无可用实测数据")
    vals = list(rho_per_topic.values())
    stat = min(vals) if require_all else sum(vals) / len(vals)
    ok = stat >= rho_threshold
    detail = (f"共 {len(vals)} 个最小充分 topic，冗余率范围 "
              f"[{min(vals):.3f}, {max(vals):.3f}]，中位数 "
              f"{float(np.median(vals)):.3f}")
    if not ok and not require_all:
        ok = sum(vals) / len(vals) >= rho_threshold
    return HypothesisResult("H1", H1_STATEMENT, ok, stat, rho_threshold, detail)


# =========================================================================
# H2 稳定性：最小充分集跨场景不变
# =========================================================================
H2_STATEMENT = (
    "S* 在不同飞行场景/不同时段下保持不变，即充分性判据 Φ 对场景不敏感，"
    "因而可离线预配置为固定语义配置库"
)

H2_OVERLAP_THRESHOLD = 0.90   #: 场景间 S* 交集的 Jaccard 相似度下限

#: topic → 上位语义类别。H2 的**类别级**比较把细粒度字段粗化到上位语义面
#: 语义面上，规避"同一语义面下个别字段的可得性差异"造成的伪不稳定性。
TOPIC_CATEGORY: dict[str, str] = {
    "vehicle_gps_position": "position",
    "vehicle_local_position": "position",
    "vehicle_attitude": "attitude",
    "vehicle_status": "status",
    "battery_status": "power",
    "estimator_status": "estimator",
    "sensors_status_imu": "sensor",
    "system_power": "power",
    "esc_status": "actuator",
    "telemetry_status": "link",
    "vehicle_land_detected": "landing",
    "vehicle_command": "command",
    "trajectory_setpoint": "command",
}

_CATEGORY_CN = {
    "position": "位置", "attitude": "姿态", "status": "运行状态",
    "power": "动力供电", "estimator": "估计器", "sensor": "传感器",
    "actuator": "动力执行", "link": "链路", "landing": "起降",
    "command": "指令", "other": "其他",
}


def semantic_category(topic: str, field: str | None = None) -> str:
    """把 ``(topic, field)`` 归到上位语义类别。

    GPS 的速度字段（``vel_*``）语义上属"运动学"而非"位置"，此处单列
    ``kinematics``，与 ``vehicle_attitude`` 的"姿态"区分。
    """
    cat = TOPIC_CATEGORY.get(topic, "other")
    if cat == "position" and field and field.startswith("vel"):
        return "kinematics"
    return cat


def field_key(topic: str, field: str) -> str:
    """字段级键。"""
    return f"{topic}:{field}"


def category_key(topic: str, field: str) -> str:
    """上位语义类别级键。"""
    return semantic_category(topic, field)


@dataclass
class FieldStat:
    """单字段在一个场景/阶段内的可统计特征（H1/H2 的输入）。"""

    topic: str
    field: str
    n_samples: int
    n_unique: int
    entropy_bits: float
    ideal_bits: int
    informative: "bool | None" = None   # 显式信息性判据（浮点用相对跨度，整数用取值数）
    spread_ratio: "float | None" = None  # (max−min)/|mean|，浮点字段的信息性来源

    @property
    def key(self) -> str:
        return field_key(self.topic, self.field)

    @property
    def category(self) -> str:
        return semantic_category(self.topic, self.field)

    @property
    def degenerate(self) -> bool:
        """该场景内是否退化（可省略 → 不进入 S*）。

        优先用显式 ``informative``；缺省时退回"取值数 < 3"的粗判据。
        """
        if self.informative is not None:
            return not self.informative
        return self.n_unique < 3


def derive_s_star(stats: "list[FieldStat] | dict[str, FieldStat]",
                  universe: set[str] | None = None,
                  min_unique: int = 3,
                  granularity: str = "field") -> set[str]:
    """由实测字段特征导出某场景/阶段的 S*。

    ``S* = { 字段 ∈ universe : 该场景内非退化 }``

    直觉：Φ 要求"保留能区分监管状态的字段"；在给定场景内取值恒定
    （无有效跨度 / 取值数 < 3）的字段**不承载可区分信息**，可由默认值重建，
    故可省。

    Parameters
    ----------
    granularity:
        ``"field"`` 输出字段级键（``topic:field``）；
        ``"category"`` 输出上位语义类别键（去重后的语义面）。
    """
    items = (stats.values() if isinstance(stats, dict) else stats)
    out: set[str] = set()
    for s in items:
        if universe is not None and s.key not in universe:
            continue
        if s.informative is not None:
            keep = s.informative
        else:
            keep = s.n_unique >= min_unique
        if not keep:
            continue
        out.add(s.key if granularity == "field" else s.category)
    return out


def stability_jaccard(sets: "dict[str, set[str]]") -> dict:
    """各场景 S* 两两 Jaccard 诊断（H2 的公共内核）。"""
    names = sorted(sets)
    pairs: list[dict] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = sets[names[i]], sets[names[j]]
            jac = (len(a & b) / len(a | b)) if (a | b) else 1.0
            pairs.append({"a": names[i], "b": names[j],
                          "jaccard": float(jac), "na": len(a), "nb": len(b),
                          "n_inter": len(a & b)})
    vals = [p["jaccard"] for p in pairs]
    worst = min(pairs, key=lambda p: p["jaccard"]) if pairs else None
    return {"min": float(min(vals)) if vals else 0.0,
            "mean": float(sum(vals) / len(vals)) if vals else 0.0,
            "n_pairs": len(pairs), "pairs": pairs, "worst": worst}


def restrict_to_common_coverage(s_star: "dict[str, set[str]]",
                                coverage: "dict[str, set[str]]"
                                ) -> "tuple[dict[str, set[str]], set[str]]":
    """把各场景 S* 限制到**全体场景的共同覆盖**子集。

    朴素逐文件比较会把"某 topic 只在部分日志出现"误判为 S* 不稳定。
    限制到共同覆盖后可排除该伪影。

    Returns ``(受限后的 S*, 共同覆盖集)``。
    """
    if not coverage:
        return dict(s_star), set()
    common = set.intersection(*coverage.values())
    return ({k: (v & common) for k, v in s_star.items()}, common)


def check_h2(s_star_per_scene: dict[str, set[str]],
             overlap_threshold: float = H2_OVERLAP_THRESHOLD,
             *, universe: set[str] | None = None,
             label: str = "场景") -> HypothesisResult:
    """检验 H2：各场景 S* 两两 Jaccard 相似度的最小值。

    Parameters
    ----------
    s_star_per_scene:
        ``{场景名: 该场景下的最小充分字段集合}``。
    universe:
        若给定，先把每个场景的 S* 限制到该全集（**共同覆盖口径**），
        以消除覆盖率差异造成的伪不稳定性。
    label:
        诊断文字里的口径名（"场景"/"飞行阶段"/"共同覆盖"）。
    """
    sets = s_star_per_scene
    if universe is not None:
        sets = {k: (v & universe) for k, v in sets.items()}
    scenes = list(sets)
    if len(scenes) < 2:
        return HypothesisResult("H2", H2_STATEMENT, False, 0.0,
                                overlap_threshold, "场景数不足，无法检验稳定性")
    diag = stability_jaccard(sets)
    if diag["n_pairs"] == 0:
        return HypothesisResult("H2", H2_STATEMENT, False, 0.0,
                                overlap_threshold, "有效场景对不足")
    stat = diag["min"]
    ok = stat >= overlap_threshold
    worst = diag["worst"]
    detail = (f"{len(scenes)} 个{label}共 {diag['n_pairs']} 对比较，"
              f"Jaccard 最小 {stat:.3f}、均值 {diag['mean']:.3f}"
              + (f"；最差对 {worst['a']}↔{worst['b']} "
                 f"(|S*|={worst['na']}/{worst['nb']}, 交集 {worst['n_inter']})"
                 if worst else ""))
    return HypothesisResult("H2", H2_STATEMENT, ok, stat, overlap_threshold,
                            detail, pairs=diag["pairs"])


# =========================================================================
# H3 可计算性：端侧在线可求出
# =========================================================================
H3_STATEMENT = (
    "在 RK3588 端侧算力预算与时延预算内，S* 的提炼计算可在线完成，"
    "不构成实时性瓶颈"
)

H3_LATENCY_THRESHOLD_MS = FUSION_LATENCY_BUDGET_MS


def check_h3(measured_latency_ms: float,
             measured_tops: float = NPU_BUDGET_TOPS,
             latency_threshold: float = H3_LATENCY_THRESHOLD_MS,
             tops_threshold: float = NPU_WORST_TIER_TOPS) -> HypothesisResult:
    """检验 H3。

    参数
    ----
    measured_latency_ms:
        端侧实测提炼时延（ms）。W3 SITL 与 W4 实测后填入。
    measured_tops:
        端侧实测算力占用（TOPS@INT8）。
    tops_threshold:
        算力判定档位，默认取三档中最不利的 1.0 TOPS 档——该档通过则
        1.5/2.0 档必然通过，故作为可行性下界。
    """
    ok_lat = measured_latency_ms <= latency_threshold
    ok_ops = measured_tops <= tops_threshold
    ok = ok_lat and ok_ops
    detail = (f"时延 {measured_latency_ms:.3g} ms（预算 {latency_threshold:.0f} ms）；"
              f"算力 {measured_tops:.3f} TOPS（预算 {tops_threshold:.2f} TOPS）")
    return HypothesisResult("H3", H3_STATEMENT, ok,
                            max(measured_latency_ms / latency_threshold,
                                measured_tops / tops_threshold), 1.0, detail)


# =========================================================================
# 理论工具：可压缩冗余率与理论下界
# =========================================================================
def redundancy_ratio(entropy_bits: float, ideal_bits: int) -> float:
    """可压缩冗余率 ρ = 1 - H/B，B 为理想打包位宽。

    ρ=0 表示字段完全不可压缩（每个 bit 都承载独立信息）；
    ρ→1 表示字段近乎常量，可完全省略。
    """
    if ideal_bits <= 0:
        return 0.0
    return 1.0 - min(entropy_bits / ideal_bits, 1.0)


def theoretical_compression_floor(samples: int, alphabet: int) -> float:
    """有限样本下的熵估计误差下界（Miller–Madow）。

    样本数有限时，Shannon 熵的估计量偏差约为 ``(A-1)/(2N ln2)`` bit，
    这构成了"理想压缩比"的理论上界——任何实测冗余率不应超过
    ``1 - (h_max - eps)/B``。用于判断实测熵是否被小样本高估。
    """
    if samples <= 0 or alphabet <= 1:
        return 0.0
    return (alphabet - 1) / (2.0 * samples * math.log(2.0))


def semantic_rate_after_fusion(
    raw_bps: float,
    h_required: float,
    b_required: int,
    report_period_s: float = 1.0,
) -> float:
    """S2 提炼后的语义码率估计。

    .. math::
        R_{S2} = \\sum_{k \\in \\mathcal{S}^*}
                  \\frac{H_k}{T} \\cdot \\frac{1}{r_k}

    其中 :math:`H_k` 为字段 k 的信息量（bit），:math:`r_k` 为重编码后的
    量化级数（二者之比即压缩增益）。

    本函数以"全量码率为基准、按信息量占比折算"的方式给出估计，
    与实测 S0→S2 的整体比例一致（W1.4 实测为18.3:1）。
    """
    if raw_bps <= 0 or b_required <= 0:
        return 0.0
    # 重编码后位宽按信息量等比压缩：gain = B_required / H_required
    gain = b_required / max(h_required, 1e-9)
    return raw_bps / max(gain, 1.0) / max(report_period_s, 1e-9)