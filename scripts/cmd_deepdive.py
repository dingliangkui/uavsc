"""W1 指令深挖：逐条打印 vehicle_command 序列与来源，判断任务级 vs 遥控级。"""
from __future__ import annotations

import collections
import sys

from pyulog import ULog

CMD_NAME = {
    16: "NAV_WAYPOINT", 17: "NAV_LOITER_UNLIM", 18: "NAV_LOITER_TURNS",
    19: "NAV_LOITER_TIME", 20: "NAV_RETURN_TO_LAUNCH", 21: "NAV_LAND",
    22: "NAV_TAKEOFF", 23: "NAV_LAND_LOCAL", 24: "NAV_TAKEOFF_LOCAL",
    176: "DO_SET_MODE", 177: "DO_JUMP", 178: "DO_CHANGE_SPEED",
    179: "DO_SET_HOME", 180: "DO_SET_PARAMETER", 181: "DO_SET_RELAY",
    183: "DO_SET_SERVO", 192: "DO_REPOSITION", 193: "DO_PAUSE_CONTINUE",
    194: "DO_SET_ROI", 195: "DO_SET_ROI_LOCATION", 200: "DO_CONTROL_VIDEO",
    300: "MISSION_START", 400: "COMPONENT_ARM_DISARM",
    401: "RUN_PREARM_CHECKS", 410: "GET_HOME_POSITION",
    511: "SET_MESSAGE_INTERVAL", 512: "REQUEST_MESSAGE",
    519: "REQUEST_DATA_STREAM", 520: "REQUEST_AUTOPILOT_CAPABILITIES",
    2510: "SENSOR_PRESSURE_CAL (PX4 私有)",
}

# MAVLink source_system 惯例
SYS_NAME = {1: "AUTOPILOT(飞控)", 255: "GCS(地面站)", 0: "ALL", 2: "ONBOARD(机载)"}
COMP_NAME = {1: "AUTOPILOT1", 190: "MISSIONPLANNER/QGC", 191: "MAVPROXY",
             68: "ONBOARD_COMPUTER", 0: "ALL"}

FILES = [
    "data/raw/clover12_15_47_40.ulg",
    "data/raw/clover13_15_47_40.ulg",
    "data/raw/clover14_15_47_40.ulg",
    "data/raw/example_flight_log.ulg",
]


def dump(path: str) -> None:
    u = ULog(path)
    print("=" * 78)
    print(f"{path.split('/')[-1]}   span={(u.last_timestamp - u.start_timestamp) / 1e6:.1f}s")
    for d in u.data_list:
        if d.name not in ("vehicle_command", "vehicle_command_ack"):
            continue
        ts = d.data["timestamp"]
        t0 = ts[0]
        cmd = d.data["command"]
        n = len(ts)
        print(f"  [{d.name}] 共 {n} 条")
        cnt = collections.Counter(int(c) for c in cmd)
        for k, v in cnt.most_common():
            print(f"     cmd={k:5d}  {CMD_NAME.get(k, '??'):32s} x{v}")
        # 来源分布
        if "source_system" in d.data:
            ssrc = collections.Counter(int(x) for x in d.data["source_system"])
            print(f"     来源 system: " + ", ".join(
                f"{k}({SYS_NAME.get(k, '?')})x{v}" for k, v in ssrc.most_common()))
        if "source_component" in d.data:
            scmp = collections.Counter(int(x) for x in d.data["source_component"])
            print(f"     来源 component: " + ", ".join(
                f"{k}({COMP_NAME.get(k, '?')})x{v}" for k, v in scmp.most_common()))
        # 明细（最多 40 条）
        print(f"     明细（前 {min(40, n)} 条）:")
        keys = list(d.data.keys())
        for i in range(min(40, n)):
            parts = [f"t={(ts[i] - t0) / 1e6:7.2f}s",
                     f"cmd={int(cmd[i]):5d}",
                     f"{CMD_NAME.get(int(cmd[i]), '??'):30s}"]
            for pk in ("param1", "param2", "param3", "param4", "param5", "param6", "param7"):
                if pk in d.data:
                    v = float(d.data[pk][i])
                    if abs(v) > 1e-9:
                        parts.append(f"{pk[-1]}={v:.2f}")
            if "target_system" in d.data:
                parts.append(f"tgt={int(d.data['target_system'][i])}")
            print("       " + "  ".join(parts))


if __name__ == "__main__":
    for f in FILES:
        dump(f)
