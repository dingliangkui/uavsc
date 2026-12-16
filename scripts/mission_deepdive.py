"""公开日志（PX4 Flight Review）的任务级指令分析：航线任务、悬停、任务点序列。

区别于 ``cmd_deepdive.py``（面向本组自采的短程测试日志）：
本脚本面向含 Mission 模式的公开日志，重点提取**任务级语义**：

1. ``mission_result`` —— 任务执行过程（当前序号/总序号/是否到达/是否完成）
2. ``position_setpoint_triplet`` —— 任务点序列，``current.type`` 揭示指令类型
3. 悬停时长 —— 由 ``type==LOITER`` 段的持续时间直接测得（对应用户
   "飞到某点后悬停几分钟" 的直觉）

SETPOINT_TYPE（PX4 ``position_setpoint_s``）::

    0 = POSITION      (飞向该点)
    1 = VELOCITY      (速度控制)
    2 = LOITER        (悬停/绕圈)
    3 = TAKEOFF       (起飞)
    4 = LAND          (降落)
    5 = IDLE          (空闲)
    6 = TAKEOFF_LAND
    7 = RETURN_TO_LAUNCH
    8 = FOLLOW_TARGET
"""

from __future__ import annotations

import collections
import glob
import os
import sys

import numpy as np
from pyulog import ULog

SP_TYPE = {
    0: "POSITION(飞向该点)", 1: "VELOCITY(速度控制)", 2: "LOITER(悬停/绕圈)",
    3: "TAKEOFF(起飞)", 4: "LAND(降落)", 5: "IDLE(空闲)",
    6: "TAKEOFF_LAND", 7: "RETURN_TO_LAUNCH(返航)", 8: "FOLLOW_TARGET(跟随)",
}

#: PX4 私有/MAVLink 扩展命令补充映射
EXTRA_CMD = {
    2001: "SET_MODE(旧版)", 2003: "SET_MODE / 由 GCS 切模式",
    206: "SET_MODE(旧版)", 2501: "?", 2510: "SENSOR_PRESSURE_CAL",
}


def analyze(path: str) -> dict:
    u = ULog(path)
    res: dict = {"file": os.path.basename(path),
                 "span_s": (u.last_timestamp - u.start_timestamp) / 1e6}
    for d in u.data_list:
        if d.name == "vehicle_command":
            cmd = np.asarray(d.data["command"])
            res["commands"] = collections.Counter(int(c) for c in cmd)
            res["n_command"] = int(cmd.size)
        elif d.name == "position_setpoint_triplet":
            ts = np.asarray(d.data["timestamp"], dtype=np.float64)
            typ = np.asarray(d.data.get("current.type", []))
            lat = np.asarray(d.data.get("current.lat", []), dtype=np.float64)
            lon = np.asarray(d.data.get("current.lon", []), dtype=np.float64)
            alt = np.asarray(d.data.get("current.alt", []), dtype=np.float64)
            res["n_triplet"] = int(ts.size)
            res["type_counts"] = collections.Counter(int(t) for t in typ)
            res["triplet"] = (ts, typ, lat, lon, alt)
        elif d.name == "mission_result":
            sr = np.asarray(d.data.get("seq_reached", []))
            st = np.asarray(d.data.get("seq_total", []))
            fin = np.asarray(d.data.get("finished", []))
            res["n_mission_result"] = int(sr.size)
            res["seq_total_max"] = int(np.nanmax(st)) if st.size else 0
            res["seq_reached_max"] = int(np.nanmax(sr)) if sr.size else 0
            res["n_finished"] = int(np.sum(fin != 0)) if fin.size else 0
    return res


def loiter_segments(triplet, min_dwell_s: float = 5.0) -> list[dict]:
    """从 setpoint 序列中提取悬停/驻留段。

    判据：连续 ``current.type == 2 (LOITER)`` 且位置基本不变，
    持续时间 ≥ ``min_dwell_s``。这直接回答"飞到某点后悬停多久"。
    """
    ts, typ, lat, lon, alt = triplet
    if ts.size < 2:
        return []
    out = []
    i = 0
    n = ts.size
    while i < n:
        if int(typ[i]) == 2:
            j = i
            while j + 1 < n and int(typ[j + 1]) == 2:
                j += 1
            dwell = (ts[j] - ts[i]) * 1e-6
            if dwell >= min_dwell_s:
                out.append({
                    "start_s": float((ts[i] - ts[0]) * 1e-6),
                    "dwell_s": float(dwell),
                    "lat": float(lat[i]) if lat.size else float("nan"),
                    "lon": float(lon[i]) if lon.size else float("nan"),
                    "alt": float(alt[i]) if alt.size else float("nan"),
                })
            i = j + 1
        else:
            i += 1
    return out


def main() -> int:
    files = sorted(glob.glob("data/raw/public/*.ulg"))
    if not files:
        print("未找到公开日志，请先下载到 data/raw/public/")
        return 1
    for f in files:
        r = analyze(f)
        print("=" * 78)
        print(f"{r['file']}   时长 {r['span_s']:.0f}s")
        print(f"  vehicle_command 记录数: {r.get('n_command', 0)}")
        for k, v in (r.get("commands") or collections.Counter()).most_common():
            print(f"      {k:5d}  {EXTRA_CMD.get(k, ''):28s} x{v}")
        print(f"  position_setpoint_triplet: {r.get('n_triplet', 0)} 条")
        tc = r.get("type_counts") or collections.Counter()
        for k, v in tc.most_common():
            print(f"      type={k}  {SP_TYPE.get(k, '?'):26s} x{v}")
        if "n_mission_result" in r:
            print(f"  mission_result: {r['n_mission_result']} 条，"
                  f"seq_total={r['seq_total_max']}，"
                  f"seq_reached_max={r['seq_reached_max']}，"
                  f"finished 次数={r['n_finished']}")
        segs = loiter_segments(r["triplet"]) if "triplet" in r else []
        if segs:
            print(f"  悬停段（type=LOITER 且驻留≥5s）: {len(segs)} 段")
            for s in segs[:8]:
                print(f"      t={s['start_s']:8.1f}s 驻留={s['dwell_s']:7.1f}s "
                      f"@({s['lat']:.5f},{s['lon']:.5f}) alt={s['alt']:.1f}m")
        else:
            print("  悬停段: 无（或本日志未记录 LOITER 段）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
