"""W3.1 MAVLink 协议级编解码（pymavlink 后端）。

作用：让"语义消息"以**真实 MAVLink v2 帧**的形式在机载与地面之间传递，
从而 W3.3 的丢帧/时延失真、W3.5 的字节级指标都有真实帧长可依。

语义消息 → MAVLink 类型的映射
------------------------------
============================  ==========================  ==========
语义消息                        MAVLink 消息                 典型帧长
============================  ==========================  ==========
c / WAYPOINT / MODE            COMMAND_LONG                44 B
s / REPORT                     GLOBAL_POSITION_INT          30–31 B
t / HEALTH                     SYS_STATUS                   36–43 B
============================  ==========================  ==========

帧长为 MAVLink v2 实测值，随内容浮动（v2 对**尾零截断**，字段非零越长）。
具体数值由 ``scripts/sitl_selftest.py`` 打印，用于链路预算与失真注入的字节口径。
pymavlink 缺失时本模块仍可导入，但 :class:`MAVLinkCodec` 会报错。
"""

from __future__ import annotations

__all__ = [
    "CodecConfig",
    "MAVLinkCodec",
    "MAV_CMD_COMPONENT_ARM_DISARM",
    "MAV_CMD_DO_SET_MODE",
    "MAV_CMD_NAV_WAYPOINT",
    "MAV_TYPE_MAP",
]

from dataclasses import dataclass

from uavsc.shared.messages import SemanticMessage

try:  # pragma: no cover - 取决于运行环境
    from pymavlink.dialects.v20 import ardupilotmega as _mavlink
    _HAVE_PYMAVLINK = True
except Exception:  # noqa: BLE001
    _mavlink = None
    _HAVE_PYMAVLINK = False

#: 语义消息 (cls, kind) → MAVLink 消息类型名
MAV_TYPE_MAP = {
    ("c", "WAYPOINT"): "MAVLink_command_long_message",
    ("c", "MODE"): "MAVLink_command_long_message",
    ("s", "REPORT"): "MAVLink_global_position_int_message",
    ("t", "HEALTH"): "MAVLink_sys_status_message",
}

#: 常用 MAV_CMD
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_DO_SET_MODE = 176
MAV_CMD_COMPONENT_ARM_DISARM = 400


@dataclass(frozen=True)
class CodecConfig:
    src_system: int = 1
    src_component: int = 1
    dialect: str = "ardupilotmega"


class MAVLinkCodec:
    """语义消息 ↔ MAVLink 字节帧。"""

    def __init__(self, cfg: CodecConfig | None = None) -> None:
        if not _HAVE_PYMAVLINK:
            raise RuntimeError("pymavlink 未安装，MAVLinkCodec 不可用")
        self.cfg = cfg or CodecConfig()
        self._mav = _mavlink.MAVLink(None)
        self._parser = _mavlink.MAVLink(None)
        self._parser.robust_parsing = True

    # ---- 编码 -----------------------------------------------------------
    def encode(self, msg: SemanticMessage) -> bytes:
        """把语义消息编码为一个 MAVLink v2 帧。"""
        cls = _mavlink
        if (msg.cls, msg.kind) == ("c", "WAYPOINT"):
            m = cls.MAVLink_command_long_message(
                target_system=self.cfg.src_system,
                target_component=self.cfg.src_component,
                command=MAV_CMD_NAV_WAYPOINT, confirmation=0,
                param1=float(msg.fields.get("lat", 0.0)),
                param2=float(msg.fields.get("lon", 0.0)),
                param3=float(msg.fields.get("alt_m", 0.0)),
                param4=0.0, param5=0.0, param6=0.0, param7=0.0)
        elif (msg.cls, msg.kind) == ("c", "MODE"):
            arm = int(msg.fields.get("arm", 0))
            cmd = (MAV_CMD_COMPONENT_ARM_DISARM
                   if arm in (0, 1) else MAV_CMD_DO_SET_MODE)
            m = cls.MAVLink_command_long_message(
                target_system=self.cfg.src_system,
                target_component=self.cfg.src_component,
                command=cmd, confirmation=0, param1=float(arm),
                param2=0.0, param3=0.0, param4=0.0, param5=0.0,
                param6=0.0, param7=0.0)
        elif (msg.cls, msg.kind) == ("s", "REPORT"):
            f = msg.fields
            alt_mm = int(float(f.get("alt_m", 0.0)) * 1e3)
            m = cls.MAVLink_global_position_int_message(
                time_boot_ms=0,
                lat=int(float(f.get("lat", 0.0)) * 1e7),
                lon=int(float(f.get("lon", 0.0)) * 1e7),
                alt=alt_mm, relative_alt=alt_mm,
                vx=int(float(f.get("v_n", 0.0)) * 100),
                vy=int(float(f.get("v_e", 0.0)) * 100),
                vz=int(float(f.get("v_d", 0.0)) * 100),
                hdg=int(float(f.get("yaw", 0.0)) * 100))
        elif (msg.cls, msg.kind) == ("t", "HEALTH"):
            f = msg.fields
            ok = 1 if int(f.get("sensor_ok", 1)) else 0
            batt = int(max(0, min(100, float(f.get("battery_pct", 100.0)))))
            m = cls.MAVLink_sys_status_message(
                onboard_control_sensors_present=ok,
                onboard_control_sensors_enabled=ok,
                onboard_control_sensors_health=ok, load=0,
                voltage_battery=12000, current_battery=0,
                battery_remaining=batt, drop_rate_comm=0, errors_comm=0,
                errors_count1=0, errors_count2=0, errors_count3=0,
                errors_count4=0)
        else:
            raise ValueError(f"未映射的语义消息 ({msg.cls}, {msg.kind})")
        return bytes(m.pack(self._mav))

    def frame_length(self, msg: SemanticMessage) -> int:
        return len(self.encode(msg))

    # ---- 解码 -----------------------------------------------------------
    def parse(self, data: bytes) -> list[dict]:
        """解析一坨字节中的全部 MAVLink 帧（供遥测流回放）。"""
        msgs = self._parser.parse_buffer(bytes(data))
        out = []
        for m in (msgs or []):
            out.append({"type": type(m).__name__,
                        "msg_id": getattr(m, "get_msgId", lambda: None)()})
        return out
