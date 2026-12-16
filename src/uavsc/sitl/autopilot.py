"""W3.1 机载执行模型（AutopilotBackend 接口 + 轻量多旋翼实现）。

这是对"用仿真替代实体 SITL"决策的落点：机载端由一个**简化多旋翼运动学**
模型充当，它能消费下行指令、产生上行遥测，行为上等价于飞控在环，
但物理保真度低于 PX4 SITL + Gazebo（作为建模简化如实说明）。

可插拔设计
----------
上层（loop / distortion / metrics）只依赖 :class:`AutopilotBackend` 抽象。
真实 PX4 SITL 到位后，只需实现一个 ``PX4SITLBackend``（用 pymavlink 连 UDP
14550）并替换注入点，其余代码无需改动。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from uavsc.shared.messages import SemanticMessage, make_health, make_report

_M_PER_DEG_LAT = 111_320.0


@dataclass
class AutopilotConfig:
    """机载执行模型参数。"""

    cruise_speed_mps: float = 15.0
    max_accel_mps2: float = 4.0
    max_climb_mps: float = 3.0
    arrive_radius_m: float = 2.0
    battery_drain_pct_per_s: float = 0.02   # 巡航耗电（1.2 %/min）
    home_lat: float = 38.99
    home_lon: float = 116.00
    home_alt_m: float = 50.0
    takeoff_alt_m: float = 120.0


class AutopilotBackend(ABC):
    """机载执行后端抽象（PX4 SITL 适配器的替换点）。"""

    @abstractmethod
    def apply(self, inbound: list[SemanticMessage]) -> None:
        """消费一批下行指令。"""

    @abstractmethod
    def step(self, dt: float) -> None:
        """推进一个物理步长。"""

    @property
    @abstractmethod
    def state(self) -> dict:
        """当前机载状态（供遥测与指标取用）。"""

    def telemetry(self, seq: int, t: float) -> list[SemanticMessage]:
        """由当前状态生成上行遥测（s 报送 + t 健康）。"""
        s = self.state
        return [
            make_report(seq, t, s["lat"], s["lon"], s["alt_m"],
                        s["v_n"], s["v_e"], s["v_d"],
                        s["roll"], s["pitch"], s["yaw"], s["battery_pct"]),
            make_health(seq, t, s["estimator_conf"], s["sensor_ok"],
                        s["power_ok"], s["link_status"], s["landed"]),
        ]


class SimpleMultirotorAutopilot(AutopilotBackend):
    """简化多旋翼模型：一阶速度控制 + 到达判据 + 电量耗散。"""

    def __init__(self, cfg: AutopilotConfig | None = None) -> None:
        self.cfg = cfg or AutopilotConfig()
        c = self.cfg
        self.lat = c.home_lat
        self.lon = c.home_lon
        self.alt_m = c.home_alt_m
        self.v_n = self.v_e = self.v_d = 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self.mode = "STABILIZE"
        self.armed = 0
        self.battery_pct = 100.0
        self.estimator_conf = 1.0
        self.sensor_ok = 1
        self.power_ok = 1
        self.link_status = 1
        self.landed = 1
        self.target: tuple[float, float, float] | None = None
        self.mission_done = False
        self.t = 0.0

    # ---- 指令消费 -------------------------------------------------------
    def apply(self, inbound: list[SemanticMessage]) -> None:
        for m in inbound:
            if m.cls != "c":
                continue
            if m.kind == "WAYPOINT":
                self.target = (float(m.fields["lat"]), float(m.fields["lon"]),
                               float(m.fields.get("alt_m",
                                                  self.cfg.takeoff_alt_m)))
                self.mission_done = False
            elif m.kind == "MODE":
                if "arm" in m.fields:
                    self.armed = int(m.fields["arm"])
                if "mode" in m.fields and isinstance(m.fields["mode"], str):
                    self.mode = m.fields["mode"]

    def set_link_status(self, ok: bool) -> None:
        """由链路模型回写链路健康（进入 t 类语义）。"""
        self.link_status = 1 if ok else 0

    # ---- 运动学 ---------------------------------------------------------
    def step(self, dt: float) -> None:
        self.t += dt
        if self.armed and self.target is not None:
            dn, de, dd = self._delta_to_target()
            dist = math.hypot(dn, de)
            if dist <= self.cfg.arrive_radius_m:
                self.mission_done = True
                desired_vn = desired_ve = 0.0
            else:
                desired_vn = self.cfg.cruise_speed_mps * dn / dist
                desired_ve = self.cfg.cruise_speed_mps * de / dist
            desired_vd = max(-self.cfg.max_climb_mps,
                             min(self.cfg.max_climb_mps, dd / max(dt, 1e-9)))
            self.v_n = self._approach(self.v_n, desired_vn, dt)
            self.v_e = self._approach(self.v_e, desired_ve, dt)
            self.v_d = self._approach(self.v_d, desired_vd, dt)
        else:
            self.v_n = self._approach(self.v_n, 0.0, dt)
            self.v_e = self._approach(self.v_e, 0.0, dt)
            self.v_d = self._approach(self.v_d, 0.0, dt)

        # 位置积分（小区域平面近似）
        self.lat += self.v_n * dt / _M_PER_DEG_LAT
        m_per_deg_lon = _M_PER_DEG_LAT * math.cos(math.radians(self.lat))
        self.lon += self.v_e * dt / max(m_per_deg_lon, 1.0)
        self.alt_m -= self.v_d * dt
        self.alt_m = max(self.alt_m, self.cfg.home_alt_m)
        if self.v_n != 0.0 or self.v_e != 0.0:
            self.yaw = math.degrees(math.atan2(self.v_e, self.v_n)) % 360.0
        self.roll = 0.0
        self.pitch = 0.0

        # 电量与起降判定
        if self.armed:
            self.battery_pct = max(
                0.0, self.battery_pct - self.cfg.battery_drain_pct_per_s * dt)
        self.landed = int(self.alt_m <= self.cfg.home_alt_m + 0.5
                          and abs(self.v_d) < 0.1)

    def _delta_to_target(self) -> tuple[float, float, float]:
        assert self.target is not None
        tlat, tlon, talt = self.target
        dn = (tlat - self.lat) * _M_PER_DEG_LAT
        de = ((tlon - self.lon) * _M_PER_DEG_LAT
              * math.cos(math.radians(self.lat)))
        dd = -(talt - self.alt_m)      # down 正
        return dn, de, dd

    def _approach(self, cur: float, tgt: float, dt: float) -> float:
        step = self.cfg.max_accel_mps2 * dt
        if abs(tgt - cur) <= step:
            return tgt
        return cur + step * (1.0 if tgt > cur else -1.0)

    # ---- 状态 -----------------------------------------------------------
    @property
    def state(self) -> dict:
        return {
            "t": self.t, "lat": self.lat, "lon": self.lon,
            "alt_m": self.alt_m, "v_n": self.v_n, "v_e": self.v_e,
            "v_d": self.v_d, "roll": self.roll, "pitch": self.pitch,
            "yaw": self.yaw, "mode": self.mode, "armed": self.armed,
            "battery_pct": self.battery_pct,
            "estimator_conf": self.estimator_conf, "sensor_ok": self.sensor_ok,
            "power_ok": self.power_ok, "link_status": self.link_status,
            "landed": self.landed, "mission_done": self.mission_done,
        }

    def distance_to(self, lat: float, lon: float) -> float:
        dn = (lat - self.lat) * _M_PER_DEG_LAT
        de = (lon - self.lon) * _M_PER_DEG_LAT * math.cos(
            math.radians(self.lat))
        return math.hypot(dn, de)
