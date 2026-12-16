"""W3.4 语义级失真注入器（≥4 类，最关键；**纪律三：不可省略**）。

为什么必须有它
--------------
W3.3 的三类都是**比特级**失真：接收端"译码即知失真"（丢帧=没收到、
量化=数值有小误差、时延=晚到）。若课题只做这三类，度量就退化为
传统链路质量度量——创新点一（度量创新）不复存在。

本模块注入的是**语义级**失真：接收端**译码成功，但语义已错**。
这正是"度量对象重新界定"的落点，也是论文一的立论基础。

四类失真
--------
1. ``waypoint_offset``  航点偏移（默认 200 m）——指令意图被空间改写；
2. ``mode_confusion``   模式误切换——动作类型被改写（如 AUTO→RTL）；
3. ``priority_inversion`` 意图优先级颠倒——多条指令的相对优先级被反转；
4. ``regulatory_field_loss`` 监管字段语义缺失——位置字段丢失，合规判定不通过。

"可被接收端语义化解码恢复"的定义
--------------------------------
对每类失真给出 :class:`SemanticJudgement`：接收端在**已知的语义约束**
（容差、连续性、合规字段集）下能否恢复原意。

* 若失真幅度落在接收端语义解码容差内（如航点偏移 ≤ ``mission_tolerance_m``），
  判为 ``recoverable=True``，其价值损失按幅度连续计；
* 若语义类型/优先级/必需字段被改写，接收端无法从译码恢复，
  判为 ``recoverable=False``——这是语义失真的本质危害。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from uavsc.shared.messages import REGULATORY_REQUIRED_FIELDS, SemanticMessage

#: 四类语义失真（验收要求 ≥4）
SEMANTIC_TYPES = ("waypoint_offset", "mode_confusion",
                  "priority_inversion", "regulatory_field_loss")

_M_PER_DEG_LAT = 111_320.0
#: 语义改写为错误动作时可选的模式集合
_WRONG_MODES = ("RTL", "LAND", "LOITER", "ALT_HOLD")


@dataclass
class SemanticDistortionConfig:
    """语义级失真配置。"""

    waypoint_offset_m: float = 200.0
    #: 接收端语义解码容差（≤ 此值可被"路径/速度连续性"约束纠正）
    mission_tolerance_m: float = 50.0
    mode_confusion_prob: float = 1.0
    priority_inversion_prob: float = 1.0
    regulatory_loss_prob: float = 1.0

    @property
    def enabled(self) -> bool:
        return True


@dataclass
class SemanticJudgement:
    """一类语义失真的判据结果。"""

    type: str
    intent_preserved: bool        # 语义原意是否保留
    recoverable: bool             # 接收端能否从译码恢复
    value_loss: float             # 价值损失 ∈ [0,1]
    detail: str


# --------------------------------------------------------------------------
# 四类注入原语
# --------------------------------------------------------------------------
def offset_waypoint(msg: SemanticMessage, delta_m: float,
                    rng: np.random.Generator) -> SemanticMessage:
    """航点偏移：把目标点沿随机方位平移 ``delta_m`` 米。"""
    out = msg.copy()
    lat = float(out.fields["lat"])
    lon = float(out.fields["lon"])
    bearing = float(rng.uniform(0.0, 2.0 * math.pi))
    dn = delta_m * math.cos(bearing)
    de = delta_m * math.sin(bearing)
    out.fields["lat"] = lat + dn / _M_PER_DEG_LAT
    out.fields["lon"] = lon + de / (_M_PER_DEG_LAT * math.cos(math.radians(lat)))
    return out


def confuse_mode(msg: SemanticMessage,
                 rng: np.random.Generator) -> SemanticMessage:
    """模式误切换：把动作类型改写为错误的模式/意图。"""
    out = msg.copy()
    wrong = str(rng.choice(_WRONG_MODES))
    if out.kind == "MODE":
        out.fields["mode"] = wrong
    else:                       # 航点指令被误当成返航/降落等
        out.kind = "MODE"
        out.fields = {"mode": wrong, "arm": 1}
    return out


def invert_priorities(msgs: list[SemanticMessage]
                      ) -> list[SemanticMessage]:
    """意图优先级颠倒：反转指令队列的相对次序（优先级随之互换）。

    反转后**队首**获得最低优先级（0），即原先最优先的指令被降到最低。
    """
    out = [m.copy() for m in msgs][::-1]
    for i, m in enumerate(out):
        m.priority = i
    return out


def drop_regulatory_field(msg: SemanticMessage,
                          rng: np.random.Generator) -> SemanticMessage:
    """监管字段语义缺失：抹掉一个必需字段，使其合规判定不通过。"""
    out = msg.copy()
    field = str(rng.choice(REGULATORY_REQUIRED_FIELDS))
    out.fields.pop(field, None)
    return out


# --------------------------------------------------------------------------
# 判据
# --------------------------------------------------------------------------
def judge_offset(delta_m: float, tolerance_m: float) -> SemanticJudgement:
    recoverable = delta_m <= tolerance_m
    value_loss = min(1.0, delta_m / max(4.0 * tolerance_m, 1e-9))
    if recoverable:
        detail = (f"偏移 {delta_m:.0f} m ≤ 容差 {tolerance_m:.0f} m，"
                  f"可由连续性约束纠正")
    else:
        detail = (f"偏移 {delta_m:.0f} m > 容差 {tolerance_m:.0f} m，"
                  f"意图被空间改写，不可恢复")
    return SemanticJudgement("waypoint_offset", recoverable, recoverable,
                             value_loss, detail)


def judge_mode_confusion() -> SemanticJudgement:
    return SemanticJudgement(
        "mode_confusion", False, False, 1.0,
        "动作类型被改写，译码成功但语义错误，不可恢复")


def judge_priority_inversion() -> SemanticJudgement:
    return SemanticJudgement(
        "priority_inversion", False, False, 0.6,
        "相对优先级被反转，单条译码正确但意图次序错误")


def judge_regulatory_loss() -> SemanticJudgement:
    return SemanticJudgement(
        "regulatory_field_loss", False, False, 1.0,
        "监管必需字段缺失，合规判定不通过，不可恢复")


# --------------------------------------------------------------------------
# 注入器
# --------------------------------------------------------------------------
class SemanticDistorter:
    """四类语义失真的联合注入器（种子可复现）。"""

    def __init__(self, cfg: SemanticDistortionConfig | None = None,
                 seed: int = 0,
                 active: tuple[str, ...] = ()) -> None:
        self.cfg = cfg or SemanticDistortionConfig()
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.active = tuple(active) if active else ()

    def corrupt_one(self, msg: SemanticMessage, kind: str
                    ) -> tuple[SemanticMessage, SemanticJudgement]:
        """对单条消息施加一类语义失真，并给出判据。"""
        c = self.cfg
        if kind == "waypoint_offset":
            return (offset_waypoint(msg, c.waypoint_offset_m, self._rng),
                    judge_offset(c.waypoint_offset_m, c.mission_tolerance_m))
        if kind == "mode_confusion":
            return confuse_mode(msg, self._rng), judge_mode_confusion()
        if kind == "regulatory_field_loss":
            return (drop_regulatory_field(msg, self._rng),
                    judge_regulatory_loss())
        if kind == "priority_inversion":
            # 单条时退化为优先级置最低
            out = msg.copy()
            out.priority = 0
            return out, judge_priority_inversion()
        raise ValueError(f"未知语义失真类型 {kind}")

    def corrupt(self, msgs: list[SemanticMessage], kind: str
                ) -> tuple[list[SemanticMessage], SemanticJudgement]:
        """对一批消息施加一类语义失真（``priority_inversion`` 作用于整批）。"""
        if kind == "priority_inversion":
            return invert_priorities(msgs), judge_priority_inversion()
        out, jd = [], None
        for m in msgs:
            mm, jd = self.corrupt_one(m, kind)
            out.append(mm)
        assert jd is not None
        return out, jd

    def catalogue(self) -> list[SemanticJudgement]:
        """四类语义失真的判据清单（供报告/验收）。"""
        return [judge_offset(self.cfg.waypoint_offset_m,
                             self.cfg.mission_tolerance_m),
                judge_mode_confusion(), judge_priority_inversion(),
                judge_regulatory_loss()]
