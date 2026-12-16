"""合成 MAVLink 日志生成器（W1.2 的管线自检 + W3 的 SITL 数据预演）。

用途有二：

1. **管线自检**——在真实开源日志尚未到位时（GitHub raw 在本机受网络策略限制），
   用合成日志验证 :mod:`uavsc.logparse` 的解析、分类、字段统计是否正确。
2. **SITL 数据预演**——W3 的飞控在环环境需要 MAVLink 格式的遥测/指令流，
   本生成器输出的字节流与 PX4/ArduPilot 实际格式一致，可直接回放。

合成数据的字段结构取自 MAVLink v2 common.xml 的真实定义，但**数值是仿真的**，
因此不得用于任何需要真实飞行特性的定量结论；其唯一用途是验证软件管线与演示码率量级。

实现说明
--------
pymavlink 2.4 中 ``*_encode()`` 只构造消息对象，须再经 ``MAVLink.send()`` 才写盘；
``*_send()`` 在无连接上下文的文件写入场景下不可用。写入时直接持有文件对象，
不走 ``mavutil.mavlink_connection``（后者对裸文件路径会误判为串口设备）。

用法::

    python scripts/make_synth_log.py --out data/raw/synth.mavlink --duration 60
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

from pymavlink.dialects.v20 import common as mavlink2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# ---- 三类业务的合成参数（与开题报告表 1 画像一致）--------------------
CMD_MEAN_S = 20.0        # 任务级指令：0.05 Hz 事件触发
REPORT_PERIOD_S = 1.0    # 监管报送：1 Hz（GB 46750—2025 强制）
HEARTBEAT_PERIOD_S = 1.0
TASK_MEAN_S = 2.0        # 任务语义：0.5 Hz 事件触发（泊松均值 2 s）

LAT0, LON0, ALT0 = 39.9042, 116.4074, 80.0   # 起始点（虚构航迹）


def generate(out_path: Path, duration_s: float, seed: int) -> dict:
    """生成裸 MAVLink v2 字节流，返回统计摘要。"""
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    stamps: list[tuple[float, str]] = []
    t0 = time.time()
    t_end = t0 + duration_s
    next_cmd = t0 + rng.uniform(0, CMD_MEAN_S)
    next_report = t0
    next_task = t0

    def bump(k: str) -> None:
        counts[k] = counts.get(k, 0) + 1

    with open(out_path, "wb") as fh:
        mav = mavlink2.MAVLink(fh, srcSystem=255, srcComponent=0)

        def emit(msg) -> None:
            """发送一条报文并记录其发送时刻（裸帧无时间戳字段，需旁路保存）。"""
            mav.send(msg)
            stamps.append((time.time() - t0, msg.get_type()))

        while True:
            now = time.time()
            if now >= t_end:
                break

            if now >= next_cmd:
                emit(mav.mission_count_encode(1, 1, rng.randint(2, 12)))
                # COMMAND_LONG：target_system, target_component, command,
                # confirmation, param1..param7
                emit(mav.command_long_encode(
                    target_system=1, target_component=1,
                    command=mavlink2.MAV_CMD_NAV_WAYPOINT, confirmation=0,
                    param1=0.0, param2=0.0, param3=0.0, param4=0.0,
                    param5=LAT0 + rng.uniform(-0.01, 0.01),
                    param6=LON0 + rng.uniform(-0.01, 0.01),
                    param7=ALT0 + 30.0))
                bump("command")
                next_cmd = now + rng.expovariate(1.0 / CMD_MEAN_S)

            if now >= next_report:
                emit(mav.heartbeat_encode(
                    mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4,
                    0, 0, mavlink2.MAV_STATE_ACTIVE))
                emit(mav.global_position_int_encode(
                    int(now * 1000) & 0xFFFFFFFF,
                    int(LAT0 * 1e7), int(LON0 * 1e7),
                    int(ALT0 * 1000), int((ALT0 + 20) * 1000),
                    int(rng.uniform(-100, 100)), int(rng.uniform(-100, 100)),
                    0, int(rng.uniform(0, 360) * 100)))
                emit(mav.vfr_hud_encode(
                    12.0 + rng.uniform(-1, 1), 3.0 + rng.uniform(-0.5, 0.5),
                    int(rng.uniform(0, 360) * 100),
                    int(rng.uniform(15000, 18000)),
                    ALT0 + 20.0, rng.uniform(-0.5, 0.5)))
                emit(mav.sys_status_encode(
                    0, 0, 0, 400, 15, int(rng.uniform(-10, 10)), 50,
                    0, 0, 0, 0, 0, 0, 0, 0))
                # BATTERY_STATUS 字段顺序易错，全部用关键字参数传。
                # current_consumed / energy_consumed 为 uint16，-1 会溢出，须用 0。
                emit(mav.battery_status_encode(
                    id=0, battery_function=0, type=0,
                    temperature=int(rng.uniform(20000, 30000)),
                    voltages=(12500, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                    current_battery=1500, current_consumed=0,
                    energy_consumed=0, battery_remaining=100))
                bump("report")
                next_report = now + REPORT_PERIOD_S

            if now >= next_task:
                emit(mav.mission_current_encode(1, 0, 0, 0))
                emit(mav.mission_item_reached_encode(1))
                bump("task")
                next_task = now + rng.expovariate(1.0 / TASK_MEAN_S)

            fh.flush()
            time.sleep(0.002)

    # 旁路时间轴：裸 MAVLink 帧不携带逐帧时间戳，另存一份供统计脚本重建时序
    sidecar = out_path.with_suffix(out_path.suffix + ".stamps.csv")
    with open(sidecar, "w", encoding="utf-8", newline="") as sfh:
        w = csv.writer(sfh)
        w.writerow(["seq", "t_rel_s", "msgname"])
        for i, (t, name) in enumerate(stamps):
            w.writerow([i, f"{t:.6f}", name])

    return {
        "path": str(out_path),
        "stamps": str(sidecar),
        "duration_s": round(duration_s, 2),
        "size_bytes": out_path.stat().st_size,
        "messages": len(stamps),
        **counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synth.mavlink")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=20261010)
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    info = generate(out, args.duration, args.seed)
    print("已生成合成日志：")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print("\n注意：数值为仿真合成，不得用于任何需要真实飞行特性的定量结论。")


if __name__ == "__main__":
    main()
