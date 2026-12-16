"""W3.1 SITL 桥接：把机载执行模型接入自研仿真框架。

桥接层负责三件事：
1. 把机载模型包成"可 step 的飞控"，并驱动其运动学；
2. 用 :class:`MAVLinkCodec` 把上行遥测编成**真实 MAVLink 帧**并支持回放；
3. 提供 W3.1 验收用的**稳定性运行**（≥30 min 无发散）。

上层 W3.2 的双向链路闭环在此之上叠加链路模型 L(t) 与失真注入，
本层不关心链路——它只保证"协议级在环"这件事成立。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uavsc.sitl.autopilot import AutopilotBackend, AutopilotConfig, \
    SimpleMultirotorAutopilot
from uavsc.shared.codec import MAVLinkCodec
from uavsc.shared.messages import SemanticMessage, make_waypoint

_M_PER_DEG_LAT = 111_320.0


@dataclass
class BridgeConfig:
    dt_s: float = 0.1
    telem_period_s: float = 1.0        # s 类按 1 Hz 上报（GB 46750）


def square_mission(lat0: float, lon0: float, alt_m: float, side_m: float = 200.0
                   ) -> list[tuple[float, float, float]]:
    """在给定中心生成一个方形航点航线（供稳定性运行与闭环使用）。"""
    dlat = side_m / _M_PER_DEG_LAT
    dlon = side_m / (_M_PER_DEG_LAT * math.cos(math.radians(lat0)))
    return [(lat0, lon0, alt_m),
            (lat0 + dlat, lon0, alt_m),
            (lat0 + dlat, lon0 + dlon, alt_m),
            (lat0, lon0 + dlon, alt_m),
            (lat0, lon0, alt_m)]


class SITLBridge:
    """机载执行模型 ↔ 仿真框架的桥接。"""

    def __init__(self, autopilot: AutopilotBackend | None = None,
                 codec: MAVLinkCodec | None = None,
                 cfg: BridgeConfig | None = None) -> None:
        self.ap: AutopilotBackend = autopilot or SimpleMultirotorAutopilot()
        self.codec = codec or MAVLinkCodec()
        self.cfg = cfg or BridgeConfig()
        self.seq = 0

    # ---- 基本步进 -------------------------------------------------------
    def apply_downlink(self, msgs: list[SemanticMessage]) -> None:
        self.ap.apply(msgs)

    def step(self, dt: float | None = None) -> None:
        self.ap.step(dt if dt is not None else self.cfg.dt_s)

    def telemetry(self, t: float) -> list[SemanticMessage]:
        self.seq += 1
        return self.ap.telemetry(self.seq, t)

    # ---- 协议回放（3.1 验收：遥测流可回放）------------------------------
    def encode_stream(self, msgs: list[SemanticMessage]) -> bytes:
        return b"".join(self.codec.encode(m) for m in msgs)

    def replay(self, blob: bytes) -> list[dict]:
        return self.codec.parse(blob)

    # ---- 稳定性运行（3.1 验收：≥30 min 无发散）--------------------------
    def run_stability(self, duration_s: float = 1800.0,
                      mission: list[tuple[float, float, float]] | None = None,
                      dt: float | None = None,
                      comm_period_s: float = 30.0) -> dict:
        """飞一条航线，检验闭环长期稳定与遥测可回放。

        Returns
        -------
        dict
            ``duration_s`` / ``n_steps`` / ``diverged`` / ``max_speed_mps`` /
            ``min_battery_pct`` / ``telemetry_frames`` / ``replay_ok`` /
            ``final``（末状态）。
        """
        dt = dt if dt is not None else self.cfg.dt_s
        cfg: AutopilotConfig = getattr(self.ap, "cfg", AutopilotConfig())
        if mission is None:
            mission = square_mission(cfg.home_lat, cfg.home_lon,
                                     cfg.takeoff_alt_m)
        # 解锁
        self.ap.apply([SemanticMessage("c", "MODE", 0.0, 0, 20,
                                       {"mode": "AUTO", "arm": 1})])
        n = int(round(duration_s / dt))
        wi = 0
        t = 0.0
        t_next_cmd = 0.0
        diverged = False
        max_speed = 0.0
        min_batt = 100.0
        frames = 0
        blob_chunks: list[bytes] = []
        t_next_telem = 0.0
        for _ in range(n):
            if t >= t_next_cmd:
                wp = mission[wi % len(mission)]
                self.apply_downlink([make_waypoint(self.seq, t, *wp)])
                wi += 1
                t_next_cmd += comm_period_s
            self.step(dt)
            t += dt
            s = self.ap.state
            spd = math.hypot(s["v_n"], s["v_e"])
            max_speed = max(max_speed, spd)
            min_batt = min(min_batt, s["battery_pct"])
            finite = all(math.isfinite(s[k]) for k in
                         ("lat", "lon", "alt_m", "v_n", "v_e", "v_d"))
            if (not finite or spd > cfg.cruise_speed_mps * 2.0
                    or s["battery_pct"] < 0.0 or s["alt_m"] < -1.0):
                diverged = True
                break
            if t >= t_next_telem:
                tm = self.telemetry(t)
                blob_chunks.append(self.encode_stream(tm))
                frames += len(tm)
                t_next_telem += self.cfg.telem_period_s
        blob = b"".join(blob_chunks)
        parsed = self.replay(blob)
        return {
            "duration_s": duration_s, "n_steps": n, "diverged": diverged,
            "max_speed_mps": max_speed, "min_battery_pct": min_batt,
            "telemetry_frames": frames, "telemetry_bytes": len(blob),
            "replay_ok": bool(len(parsed) >= frames),
            "final": self.ap.state,
        }
