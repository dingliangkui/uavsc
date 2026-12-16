"""PX4 ULog（``.ulg``）解析后端。

为什么需要独立后端
------------------
开题报告设想的数据来源是公开飞行日志。实际取到的样本是 PX4 原生 **ULog**
格式，而非 MAVLink 字节流：ULog 是 PX4 自己的二进制日志，记录的是**内部
topic**（``vehicle_gps_position``/ ``battery_status`` / ``vehicle_command`` …），
不是 MAVLink 报文。两者的解析路径完全不同：

* MAVLink 流（``.tlog`` / ``.bin`` / ``.mavlink``）—— 走 :mod:`uavsc.logparse`
* ULog（``.ulg``）—— 走本模块，用 :mod:`pyulog` 读取

业务分类口径
------------
ULog 没有 MAVLink 的 ``msgname``，本模块建立 ``TOPIC_CLASS_MAP``，把 PX4
内部 topic 归入开题报告表 1 的三类业务。

重要口径说明（2026-10-10 修正）
--------------------------------
初版把 ``sensor_combined`` / ``sensor_accel`` / ``optical_flow`` 等**原始传感器
采样流**划入 ``t`` 类，理由写作"传感器观测是语义提炼的对象"。该口径有误，已修正：

原始 IMU/光流/测距采样是**机载闭环的输入**，在飞控内部消费，从不下传给监管方，
把它计入星地链路需求是凭空放大了业务量。真正的"任务载荷语义"应指载荷产生的
成果数据（目标检测、点云、影像解译结果）。

修正方案（路线 A）—— t 类重定义为**平台健康与状态语义**：
当前公开 PX4/ArduPilot 日志不含任何载荷 topic（已核查 60 个 topic，无camera/
payload/object/track/lidar 等），故t 类取"飞控降级后仍须外传的最小平台状态集合"，
既保住"三类异构业务"的研究结构，又完全落在实测数据支撑范围内：

* ``c`` 任务级指令—— 控制与指令类 topic（``vehicle_command`` /
  ``trajectory_setpoint`` / ``manual_control_setpoint`` / ``actuator_*`` 等）。
  该类对应约束 C1（零语义错误），**不做语义提炼**。
* ``s`` 监管报送与遥测—— 位置/姿态/电量/运行状态，对应 GB 46750 要求。
* ``t`` 平台健康与状态语义—— 估计器置信度、传感器健康、动力与供电、
  链路自身状态、起降与任务结果。均为低频小报文，是"降级后仍须外传"的底线。
* ``onboard`` 机载内部流—— 原始传感器采样与控制量，**不上链**，
  仅作为 W2 业务流量建模的上游输入，不计入链路需求。

未列入映射的 topic 归为 ``other``。
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path

# ---- ULog topic → 业务类别映射（单一数据源）---------------------------
TOPIC_CLASS_MAP: dict[str, str] = {}

# 任务级指令（c）：控制/指令/设定点。对应约束 C1，不做语义提炼
for _t in (
    "vehicle_command", "vehicle_command_ack", "trajectory_setpoint",
    "position_setpoint_triplet", "position_setpoint",
    "manual_control_setpoint", "offboard_control_mode",
    "vehicle_attitude_setpoint", "vehicle_rates_setpoint",
    "vehicle_control_mode", "vehicle_constraints", "safety",
    "commander_state", "multirotor_motor_limits",
):
    TOPIC_CLASS_MAP[_t] = "c"

# 监管报送与遥测（s）：位置/姿态/电量/运行状态，对应 GB 46750 报送要求
for _t in (
    "vehicle_gps_position", "vehicle_local_position", "vehicle_global_position",
    "vehicle_attitude", "vehicle_velocity_xyz",
    "battery_status", "vehicle_status", "vehicle_status_flags",
    "home_position", "vehicle_air_data",
):
    TOPIC_CLASS_MAP[_t] = "s"

# 平台健康与状态语义（t）：飞控降级后仍须外传的最小状态集合。
# 均为低频小报文，承载"平台是否可继续执行任务"的判据。
for _t in (
    # 估计器置信度——定位解算质量，是监管判定位置可信度的依据
    "estimator_status", "estimator_status_flags",
    "estimator_innovation_test_ratios", "estimator_innovation_variances",
    "estimator_innovations", "estimator_sensor_bias",
    "estimator_event_flags",
    # 传感器健康——多传感器冗余一致性
    "sensors_status_imu", "sensor_preflight", "sensor_preflight_mag",
    "sensor_selection",
    # 动力与供电健康
    "esc_status", "system_power", "actuator_motor_status",
    "actuator_armed", "actuator_outputs", "actuator_controls_0",
    # 链路自身状态——星地链路的丢包/误码率须回传供监管端评估
    "telemetry_status", "logger_status", "cpuload",
    # 起降与任务结果
    "vehicle_land_detected", "takeoff_status", "landed_state",
    "mission_result", "parameter_update", "test_motor",
    "rate_ctrl_status", "hover_thrust_estimate", "vehicle_imu_status",
):
    TOPIC_CLASS_MAP[_t] = "t"

# 机载内部流（onboard）：原始传感器采样与控制回路量，**不上链**。
# 显式保留该类而非归入 other，以便 W2 业务流量建模取用其强度，
# 且在报告中明示"这些数据不计入星地链路需求"，避免口径混淆。
#
#判据：该 topic 是控制回路的被控量/反馈量（机载消费），还是机载产出、
#       需外传给监管方的状态量。前者归onboard，后者归 t/s。
for _t in (
    # 原始传感器采样
    "sensor_combined", "sensor_accel", "sensor_gyro", "sensor_baro",
    "sensor_mag", "optical_flow", "distance_sensor",
    "vehicle_imu", "estimator_states",
    # 控制回路量：角速度/角加速度/线加速度为被控量反馈，机载闭环消费
    "vehicle_angular_velocity", "vehicle_angular_acceleration",
    "vehicle_acceleration",
):
    TOPIC_CLASS_MAP[_t] = "onboard"

#: 四类口径的中文名。前三类对应开题报告表 1 的业务分类；
#: ``onboard`` 为机载内部流，不上链、不计入链路需求。
CLASS_NAMES = {
    "c": "任务级指令",
    "s": "监管报送与遥测",
    "t": "平台健康与状态语义",
    "onboard": "机载内部流（不上链）",
}

#: 计入星地链路需求的业务类别
UPLINK_CLASSES = ("c", "s", "t")

#: ``c`` 类的三层细分（2026-10-10 引入）。
#:
#: 原口径把 c 类统称"任务级指令"，但实测发现本组自采日志中
#: **任务级指令为 0 条**，全部是平台操作指令。三者性质完全不同，
#: 上报策略也不同：
#:
#: - ``task``     任务级（改变"飞什么"）—— 语义提炼的**唯一对象**；
#:   载体 ``MISSION_ITEM`` / ``NAV_WAYPOINT`` / ``NAV_LOITER_*`` /
#:   ``NAV_TAKEOFF|LAND|RTL`` / ``DO_REPOSITION`` / ``DO_SET_ROI``。
#:   时间尺度为规划级（秒–分钟），实测悬停样本最长 772.7 s。
#: - ``platform`` 平台级（改变"怎么飞"）—— 枚举小集合，1–2 bit 可承载；
#:   载体 ``DO_SET_MODE`` / ``COMPONENT_ARM_DISARM`` / ``DO_SET_PARAMETER``。
#: - ``control``  控制级（微秒–毫秒闭环内环）—— **不上链**；
#:   载体 ``SET_ATTITUDE_TARGET`` / ``SET_POSITION_TARGET_*`` /
#:   ``vehicle_rates_setpoint``。实测占 c 类采样的 99.6%。
#:
#: 判据与 command_id 映射见 ``scripts/feature_stats.py::COMMAND_LEVEL_MAP``。
COMMAND_LEVELS = {
    "task": "任务级指令（改变飞什么）——语义提炼对象",
    "platform": "平台级指令（改变怎么飞）——枚举小集合",
    "control": "控制级（闭环内环）——不上链",
}

#: ``c`` 类 topic 的三层归属（topic 粒度，2026-10-10 引入）。
#:
#: ``command_id`` 粒度的映射见 ``scripts/feature_stats.py::COMMAND_LEVEL_MAP``
#: ——那是在**单条指令**上判定层级。本节是 **topic 粒度**的粗分，供
#: :func:`uavsc.ulogparse` 的码率聚合使用，两者不可混用：
#:
#: * ``vehicle_command`` 这一个 topic 内部**同时含** task 与 platform 两级
#:   指令，topic 粒度无法再细分，故整体归入 ``task`` 桶并在报告中注明
#:   "以 platform 为主（实测任务级 0 条）"；精确切分须走 command_id 路径。
#: * ``control`` 桶的 topic 是闭环内环量，**从不上链**，必须单列剔除，
#:   否则会像初版那样把 81.6% 的回环量误算进链路需求。
C_TOPIC_LEVELS: dict[str, str] = {
    # 任务与平台指令（上链，语义提炼对象）—— vehicle_command 内部含两级
    "vehicle_command": "task",
    "vehicle_command_ack": "task",
    "trajectory_setpoint": "task",
    "position_setpoint_triplet": "task",
    "position_setpoint": "task",
    # 平台级：飞控模式与运行状态设定
    "vehicle_control_mode": "platform",
    "vehicle_constraints": "platform",
    "commander_state": "platform",
    "safety": "platform",
    # 控制级：闭环内环量，不上链
    "manual_control_setpoint": "control",
    "offboard_control_mode": "control",
    "vehicle_attitude_setpoint": "control",
    "vehicle_rates_setpoint": "control",
    "multirotor_motor_limits": "control",
}

#: c 类三层的中文名，供表头与报告直接引用。
C_LEVEL_NAMES: dict[str, str] = {
    "task": "任务/平台级指令（可上链）",
    "platform": "平台级设定（可上链）",
    "control": "控制内环（不上链）",
}

#: 三层中真正计入星地链路需求的层
C_UPLINK_LEVELS = ("task", "platform")


def c_level_of(topic: str) -> str:
    """c 类 topic 的三层归属；未登记者归 ``control``（保守：默认不上链）。"""
    return C_TOPIC_LEVELS.get(topic, "control")


def classify_topic(name: str) -> str:
    return TOPIC_CLASS_MAP.get(name, "other")


@dataclass
class TopicRecord:
    """单条topic 采样记录。"""

    topic: str
    biz_class: str
    timestamp_s: float
    payload_bytes: int
    field_count: int
    fields: dict = field(default_factory=dict)


@dataclass
class ULogStats:
    """单个 ULog 文件的解析汇总。"""

    path: str
    fmt: str
    duration_s: float
    bytes_on_disk: int
    total_samples: int
    per_class_counts: dict[str, int]
    per_class_bytes: dict[str, int]
    per_topic_counts: dict[str, int]
    per_topic_bytes: dict[str, int]
    per_topic_hz: dict[str, float]
    topic_fields: dict[str, list[str]]
    start_time_utc: str = ""
    records: list[TopicRecord] = field(default_factory=list)

    @property
    def parse_rate(self) -> float:
        return 1.0 if self.total_samples else 0.0

    def class_bps(self, cls: str) -> float:
        """某类业务的实测净荷码率（bps）。

        按字段的物理类型估算净荷位数——ULog 的存储格式与 MAVLink 打包不同
        （含量化的 uint16/uint32 缩放值），故此处按"理想打包净荷"估算，
        作为需求量级的下界参考。
        """
        if self.duration_s <= 0:
            return 0.0
        return self.per_class_bytes.get(cls, 0) * 8 / self.duration_s



def _field_bits_per_row(data: dict) -> int:
    """估算一条采样的净荷位数（对所有非 timestamp 字段求和，按 dtype 位宽）。"""
    import numpy as np

    total = 0
    for k, v in data.items():
        if k == "timestamp":
            continue
        arr = np.asarray(v)
        if arr.size == 0:
            continue
        if arr.dtype.kind == "f":
            total += (32 if arr.dtype.itemsize <= 4 else 64)
        elif arr.dtype.kind == "u":
            info = np.iinfo(arr.dtype)
            total += 8 if info.max <= 255 else (16 if info.max <= 65535 else 32)
        elif arr.dtype.kind == "i":
            info = np.iinfo(arr.dtype)
            total += 8 if info.min >= -128 else (16 if info.min >= -32768 else 32)
        else:
            total += 8
    return total


def parse_ulog(path: str | Path, keep_records: bool = False,
               max_records: int | None = None,
               only_business: bool = True) -> ULogStats:
    """解析 PX4 ULog 文件。

    Parameters
    ----------
    path:
        ``.ulg`` 文件路径。
    keep_records:
        是否保留逐条记录（字段级冗余度分析需要）。
    max_records:
        逐条记录的保留上限。
    only_business:
        仅统计归入 c/s/t 三类的 topic；``other`` 类不计入业务需求。
    """
    from pyulog import ULog

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"日志不存在：{path}")

    u = ULog(str(path))
    t0 = u.start_timestamp
    t1 = u.last_timestamp
    duration = (t1 - t0) / 1e6 if (t0 and t1) else 0.0

    per_class_n: collections.Counter = collections.Counter()
    per_class_b: collections.Counter = collections.Counter()
    per_topic_n: collections.Counter = collections.Counter()
    per_topic_b: collections.Counter = collections.Counter()
    topic_fields: dict[str, list[str]] = {}
    topic_bits: dict[str, int] = {}

    total = 0
    records: list[TopicRecord] = []

    for d in u.data_list:
        name = d.name
        cls = classify_topic(name)
        if only_business and cls == "other":
            continue
        ts = d.data.get("timestamp")
        if ts is None or len(ts) == 0:
            continue
        n = len(ts)
        bits = _field_bits_per_row(d.data)
        per_topic_n[name] += n
        per_topic_b[name] += bits * n // 8
        topic_bits[name] = bits
        topic_fields[name] = [k for k in d.data.keys() if k != "timestamp"]
        per_class_n[cls] += n
        per_class_b[cls] += bits * n // 8
        total += n

        if keep_records and (max_records is None or len(records) < (max_records or 0)):
            import numpy as np
            cols = [k for k in d.data.keys() if k != "timestamp"]
            for i in range(n):
                if max_records is not None and len(records) >= max_records:
                    break
                rec = {}
                for k in cols:
                    v = d.data[k][i]
                    rec[k] = v.tolist() if isinstance(v, np.ndarray) else (
                        float(v) if isinstance(v, (np.floating,)) else
                        int(v) if isinstance(v, (np.integer, np.bool_)) else v)
                records.append(
                    TopicRecord(name, cls, (ts[i] - t0) / 1e6, bits // 8, len(cols), rec))

    per_topic_hz = {k: (v / duration if duration > 0 else 0.0)
                    for k, v in per_topic_n.items()}

    return ULogStats(
        path=str(path),
        fmt="ulg",
        duration_s=duration,
        bytes_on_disk=path.stat().st_size,
        total_samples=total,
        per_class_counts=dict(per_class_n),
        per_class_bytes=dict(per_class_b),
        per_topic_counts=dict(per_topic_n),
        per_topic_bytes=dict(per_topic_b),
        per_topic_hz=per_topic_hz,
        topic_fields=topic_fields,
        start_time_utc=getattr(u, "start_time", "") or "",
        records=records,
    )


def parse_ulog_many(paths, **kw) -> list[ULogStats]:
    out = []
    for p in paths:
        try:
            out.append(parse_ulog(p, **kw))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 跳过 {p}：{type(exc).__name__}: {exc}")
    return out


def topic_hz_mean(stats_list, topic: str) -> float:
    """某 topic 在多个文件上的时长加权平均频率（Hz）。

    必须按采样数与时长之比计算，不可对各文件的 ``per_topic_hz`` 直接求和——
    那会把 N 个文件算成 N 倍。
    """
    num = den = 0.0
    for s in stats_list:
        if topic in s.per_topic_counts:
            num += s.per_topic_counts[topic]
            den += s.duration_s
    return num / den if den > 0 else 0.0


def topic_bps_mean(stats_list) -> dict[str, float]:
    """跨文件聚合的每 topic 净荷码率（bps），按总时长归一。"""
    import collections

    acc: collections.Counter = collections.Counter()
    total_dur = 0.0
    for s in stats_list:
        total_dur += s.duration_s
        for t, b in s.per_topic_bytes.items():
            acc[t] += b
    if total_dur <= 0:
        return {}
    return {t: b * 8 / total_dur for t, b in acc.items()}