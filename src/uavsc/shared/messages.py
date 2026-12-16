"""W3.1 语义消息模型 —— 机载端与地面端之间传的"协议级语义消息"。

方向约定（与 W3.2 双向链路闭环一致）
------------------------------------
::

    下行  c : 地面 → 机载   任务级指令（航点 / 模式 / 解锁 / 返航）
    上行  s : 机载 → 地面   监管报送（位置 / 姿态 / 电量）
    上行  t : 机载 → 地面   平台健康（估计器置信度 / 传感器 / 供电 / 链路 / 起降）

**方向口径修正（重要）**：W1 把 c/s/t 统称"上链业务"是从"是否占用星地链路"
的角度说的；进入 W3 闭环后按真实流向拆开——c 是下行、s/t 是上行。
两者不矛盾：都占用链路，只是方向不同。

字段与位宽取自 W1 的语义最小充分集（``params/semantic_min_sufficient_set.json``）
与协议账本（``params/overhead.yaml``）。``NUMERIC_SPECS`` 里的优先级 'H'/'L'
决定量化失真时"高 6 位 / 低 3 位"的相对位宽分配（见 :mod:`uavsc.distortion.bit_level`）。
"""

from __future__ import annotations

__all__ = [
    "CLASS_DIRECTION",
    "NUMERIC_SPECS",
    "QUANT_SPAN",
    "REGULATORY_REQUIRED_FIELDS",
    "REGULATORY_FOUR_CLASSES",
    "REGULATORY_CLASS_FIELDS",
    "regulatory_four_classes_ok",
    "SemanticMessage",
    "make_health",
    "make_mode",
    "make_report",
    "make_waypoint",
]

import copy
from dataclasses import dataclass, field

#: 语义字段数值规格 ``name -> (vmin, vmax, 优先级)``。
#: 优先级 'H'（high）给监管关键量（经纬高），'L'（low）给派生量（速度/姿态/电量）。
NUMERIC_SPECS: dict[str, tuple[float, float, str]] = {
    "lat": (-90.0, 90.0, "H"),
    "lon": (-180.0, 180.0, "H"),
    "alt_m": (-500.0, 12000.0, "H"),
    "v_n": (-40.0, 40.0, "L"),
    "v_e": (-40.0, 40.0, "L"),
    "v_d": (-10.0, 10.0, "L"),
    "roll": (-180.0, 180.0, "L"),
    "pitch": (-90.0, 90.0, "L"),
    "yaw": (0.0, 360.0, "L"),
    "battery_pct": (0.0, 100.0, "L"),
    "estimator_conf": (0.0, 1.0, "L"),
}

#: 量化用的**作业区局域跨度**（不是全球量程！）。
#: 低空监管作业区通常只有数公里，若按全球 ±90° 量化，6 bit 步长会是数百公里，
#: 量化失真将失去物理意义。故 lat/lon 取 ±0.025°（≈2.8 km）跨度，
#: 使 3/6/10/16 bit 分别对应 ≈0.7 km / 87 m / 5 m / 0.08 m 的水平步长。
QUANT_SPAN: dict[str, float] = {
    "lat": 0.05, "lon": 0.05, "alt_m": 400.0,
    "v_n": 40.0, "v_e": 40.0, "v_d": 10.0,
    "roll": 90.0, "pitch": 90.0, "yaw": 360.0,
    "battery_pct": 100.0, "estimator_conf": 1.0,
}

#: GB 46750—2025 运行识别信息四类（合规口径）。
#: 官方表述为「开机后和飞行全过程主动报送自身身份、位置、速度、状态等信息」；
#: 「等」为开放式列举，故四类是最低必报集，不排斥附加信息（姿态、电量等）。
REGULATORY_FOUR_CLASSES = ("identity", "position", "velocity", "status")

#: 四类 → 实现层可变字段的映射（口径统一，2026-11-10）。
#: identity 与 status 为**固定字段**：身份（唯一产品识别码/实名登记标志）在
#: 链路会话建立时注册、其后由帧头的链路层标识关联；运行状态（标准表 3 数据项
#: 015，1 B 六值枚举）随帧头携带。二者不随 φ 变化、不参与语义提炼、不计入
#: b_k(φ)，故在此记为空元组。公开 PX4 日志不含身份标识字段，这是
#: 「标准合规口径 → 日志可观测口径」的映射简化（论文一 §3.3 已说明）。
REGULATORY_CLASS_FIELDS = {
    "identity": (),                      # 固定标识，帧头/会话注册承载
    # fix_type 与 lat/lon/alt 同属位置类：没有它无法判定位置是否可用
    # （2D fix / 无解 / RTK 固定解的坐标可信度不同），故一并硬校验。
    "position": ("lat", "lon", "alt_m", "fix_type"),
    "velocity": ("v_n", "v_e", "v_d"),
    "status": (),                        # 1 B 枚举，帧头承载
}

#: 监管报送（s）中**受 φ 影响、需逐条校验**的可变位置核心字段。
#: 注意：这不是四类齐备判据本身；完整判定见 regulatory_four_classes_ok()。
#: 保留原名以兼容既有调用（compliance_ok 的时空基准判据），不改行为。
REGULATORY_REQUIRED_FIELDS = ("lat", "lon", "alt_m", "fix_type")

#: 业务类别 → 方向
CLASS_DIRECTION = {"c": "downlink", "s": "uplink", "t": "uplink"}


@dataclass
class SemanticMessage:
    """一条协议级语义消息（与 MAVLink 报文一一对应的抽象）。"""

    cls: str                       # 'c' | 's' | 't'
    kind: str                      # 语义类型名，如 'WAYPOINT'/'REPORT'/'HEALTH'
    t_send: float                  # 发送时刻（s）
    seq: int                       # 序号（同一方向内单调）
    priority: int = 0              # 越大越优先
    fields: dict = field(default_factory=dict)

    @property
    def direction(self) -> str:
        return CLASS_DIRECTION[self.cls]

    def numeric_items(self) -> dict[str, float]:
        """所有可量化字段（用于比特级量化失真）。"""
        return {k: float(v) for k, v in self.fields.items()
                if k in NUMERIC_SPECS and isinstance(v, (int, float))}

    def copy(self, **kw) -> "SemanticMessage":
        m = copy.deepcopy(self)
        for k, v in kw.items():
            setattr(m, k, v)
        return m

    def compliance_ok(self) -> bool:
        """监管合规判据（当前只对 s 类有意义）。

        s 类须含全部监管必需字段且为数值；缺任一即不达标
        （对应 3.4 的"监管字段语义缺失 → 合规判定不通过"）。
        """
        if self.cls != "s":
            return True
        for f in REGULATORY_REQUIRED_FIELDS:
            v = self.fields.get(f)
            if v is None or not isinstance(v, (int, float)):
                return False
        return True

    def payload_bytes(self) -> int:
        """W1 口径下的估算净荷字节数（字段级，供链路预算取用）。"""
        # 经纬高各 4B、速度 2B×3、姿态 2B×3、电量 1B、其余 1B
        width = {"lat": 4, "lon": 4, "alt_m": 4, "v_n": 2, "v_e": 2, "v_d": 2,
                 "roll": 2, "pitch": 2, "yaw": 2, "battery_pct": 1,
                 "estimator_conf": 1}
        return sum(width.get(k, 1) for k in self.fields)


def regulatory_four_classes_ok(msg: "SemanticMessage") -> bool:
    """按 GB 46750—2025 判定 s 报文「四类齐备」（C_s 的可执行口径）。

    合规核心 = 固定字段（identity / status，由帧头与会话注册恒定携带、
    不随 φ 变化）+ 可变字段（position / velocity）。故实现上只需校验可变
    两类是否齐备，固定两类视为恒在。若 φ 低到裁掉速度层，本函数返回
    False —— 这正是 C3 硬约束（φ_s ≥ 0.92）与
    ``SemanticExtractor.verify_phi_anchors()`` 层保护要排除的不可部署配置。
    """
    if msg.cls != "s":
        return True
    for names in REGULATORY_CLASS_FIELDS.values():
        if not names:                    # 固定字段，恒在
            continue
        if not all(n in msg.fields and isinstance(msg.fields[n], (int, float))
                   for n in names):
            return False
    return True


# --------------------------------------------------------------------------
# 构造器
# --------------------------------------------------------------------------
def make_waypoint(seq: int, t_send: float, lat: float, lon: float,
                  alt_m: float, priority: int = 10) -> SemanticMessage:
    """c 类：航点指令。"""
    return SemanticMessage("c", "WAYPOINT", t_send, seq, priority,
                           {"mode": "WAYPOINT", "lat": lat, "lon": lon,
                            "alt_m": alt_m})


def make_mode(seq: int, t_send: float, mode: str, arm: int,
              priority: int = 20) -> SemanticMessage:
    """c 类：模式/解锁指令。"""
    return SemanticMessage("c", "MODE", t_send, seq, priority,
                           {"mode": mode, "arm": arm})


def make_report(seq: int, t_send: float, lat: float, lon: float, alt_m: float,
                v_n: float = 0.0, v_e: float = 0.0, v_d: float = 0.0,
                roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0,
                battery_pct: float = 100.0, fix_type: int = 3,
                priority: int = 5) -> SemanticMessage:
    """s 类：监管报送。``fix_type`` 默认 3（3D 定位），与提炼层标称值一致。"""
    return SemanticMessage("s", "REPORT", t_send, seq, priority, {
        "lat": lat, "lon": lon, "alt_m": alt_m, "fix_type": fix_type,
        "v_n": v_n, "v_e": v_e,
        "v_d": v_d, "roll": roll, "pitch": pitch, "yaw": yaw,
        "battery_pct": battery_pct})


def make_health(seq: int, t_send: float, estimator_conf: float = 1.0,
                sensor_ok: int = 1, power_ok: int = 1, link_status: int = 1,
                landed: int = 0, priority: int = 3) -> SemanticMessage:
    """t 类：平台健康与状态语义。"""
    return SemanticMessage("t", "HEALTH", t_send, seq, priority, {
        "estimator_conf": estimator_conf, "sensor_ok": sensor_ok,
        "power_ok": power_ok, "link_status": link_status, "landed": landed})
