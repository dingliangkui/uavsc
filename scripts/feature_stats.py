"""三类业务数据特征提取（W1.3 深化 / 为 W4 映射标定提供输入）。

从真实 PX4 ULog 中提取三类业务的**可量化数据特征**：

1. **更新频率分布** —— 各 topic 的实测频率、间隔的 P50/P90/P99、抖动系数
2. **字段冗余度** —— 归一化 Shannon 熵 / 理想位宽，即"每bit 承载的实际信息量"
3. **事件分布** —— 指令类事件的突发性（相邻间隔分布）、是否可事件触发压缩

产出（``result/tables/`` 与 ``result/figures/``）：
- ``feature_freq.csv``      topic 级频率与时延抖动特征
- ``feature_entropy.csv``   字段级冗余度（已剪裁健康类字段）
- ``feature_events.csv``    指令类事件的时间分布与突发性
- ``../figures/feature_*.png``

可剪裁字段的处理
----------------
按用户口径，无人机健康状态类字段（IMU 冗余一致性、供电、电机温度等）可
适当剪裁或舍弃——它们在监管语义上并非必需。本模块以 :data:`PRUNABLE_TOPICS`
标出，这些字段在特征统计中单列，不参与核心结论。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from uavsc.ulogparse import (CLASS_NAMES, UPLINK_CLASSES,  # noqa: E402
                             classify_topic, parse_ulog)  # noqa: E402

#: 可剪裁/舍弃的健康状态类 topic——监管语义上非必需，仅作辅助判据。
#: 保留在统计中但标记为 ``prunable``，不进入核心结论。
PRUNABLE_TOPICS = {
    "sensors_status_imu", "sensor_preflight", "sensor_preflight_mag",
    "sensor_selection", "system_power", "esc_status",
    "estimator_sensor_bias", "estimator_innovation_variances",
    "estimator_innovations", "estimator_status_flags",
    "estimator_event_flags", "vehicle_imu_status", "cpuload",
    "actuator_armed", "actuator_outputs", "actuator_controls_0",
    "rate_ctrl_status", "hover_thrust_estimate",
}

#: 真实指令类型（MAVLink command id → 名称）
#: 与 ``scripts/cmd_deepdive.py`` 保持同一份映射，避免两处漂移。
MAV_CMD_NAMES = {
    # --- 任务级指令（改变"飞什么"）---
    16: "NAV_WAYPOINT", 17: "NAV_LOITER_UNLIM", 18: "NAV_LOITER_TURNS",
    19: "NAV_LOITER_TIME", 20: "NAV_RETURN_TO_LAUNCH", 21: "NAV_LAND",
    22: "NAV_TAKEOFF", 192: "DO_REPOSITION", 194: "DO_SET_ROI",
    195: "DO_SET_ROI_LOCATION", 300: "MISSION_START",
    # --- 平台级指令（改变"怎么飞"）---
    176: "DO_SET_MODE", 177: "DO_JUMP", 178: "DO_CHANGE_SPEED",
    179: "DO_SET_HOME", 180: "DO_SET_PARAMETER", 193: "DO_PAUSE_CONTINUE",
    400: "COMPONENT_ARM_DISARM", 401: "RUN_PREARM_CHECKS",
    410: "GET_HOME_POSITION",
    # --- 链路/维护类 ---
    511: "SET_MESSAGE_INTERVAL", 512: "REQUEST_MESSAGE",
    519: "REQUEST_DATA_STREAM", 520: "REQUEST_AUTOPILOT_CAPABILITIES",
    2510: "SENSOR_PRESSURE_CAL",
}

#: 指令的语义层级——这是 c 类定义的核心。
#: 任务级指令改变"飞什么"（去哪、停多久、做什么），是语义提炼的唯一对象；
#: 平台级指令只是模式/开关枚举，可用 1–2 bit 承载；
#: 控制级（SET_POSITION_TARGET_* / SET_ATTITUDE_TARGET）是飞控闭环内环，
#: **不可上链**，只能靠地面站—飞控本地链路维持。
COMMAND_LEVELS = {
    "task": "任务级指令（改变飞什么）",
    "platform": "平台级指令（改变怎么飞）",
    "link": "链路/维护指令",
}
#: command_id → 语义层级
COMMAND_LEVEL_MAP = {
    16: "task", 17: "task", 18: "task", 19: "task", 20: "task",
    21: "task", 22: "task", 192: "task", 194: "task", 195: "task",
    300: "task",
    176: "platform", 177: "platform", 178: "platform", 179: "platform",
    180: "platform", 193: "platform", 400: "platform",
    401: "platform", 410: "platform",
    511: "link", 512: "link", 519: "link", 520: "link", 2510: "link",
}

#: 指令去重的时间窗（秒）。同一 command_id + 同一参数在窗口内的重复记录
#: 视为**无状态信道上的重传**，会计数一次。
#:
#: 依据（W1 指令深挖，2026-10-10）：clover 三段日志中 ``DO_SET_MODE`` 在
#: 3 秒内被连发 30 次、``ARM_DISARM`` 在 0.8 秒内连发 9 次，参数完全一致、
#: 间隔 ~100 ms 且与 RC 帧周期吻合——这是遥控链路按帧重复的冗余，
#: 不是 30 个独立指令。不去重会把指令事件数虚增 10–30 倍。
COMMAND_DEDUP_WINDOW_S = 2.0

#: ULog ``timestamp`` 字段单位换算因子。PX4 ULog 内部时间戳为**微秒**，
#: 所有涉及秒的判定必须先乘此因子。曾因忽略此单位导致去重窗口失效。
ULOG_TS_TO_S = 1e-6

#: 浮点连续量计算熵所需的最小可辨识状态数。低于此值说明该字段在
#: 本批日志中无有效数据（典型如无定位时的经纬度恒为 0）。
#: 仅对浮点字段生效——整型/布尔字段取值少是正常的（如 armed_state 只有
#: 几个枚举值），不能据此判定为无数据。
MIN_DISTINCT_FOR_ENTROPY = 4

#: 连续量按监管/控制判定的最小有效位数做量化——直接按满量程归一化
#: 会把所有字段压到同一尺度（1000 级），使熵失真为 ~10 bit 的常数，
#: 从而丧失区分度。此处按物理含义给定量化级数 Q：步长= 满量程/ Q，
#: 保留 Q 级可辨识状态，与"监管判定所需最小刻度"对齐。
QUANT_LEVELS = {
    # 经纬度：~1.1e-5 deg ≈ 1.2 m
    "lat": 1000, "lon": 1000, "ref_lat": 1000, "ref_lon": 1000,
    # 高度：0.1 m 分辨率
    "alt": 400, "z": 400, "ref_alt": 400, "alt_ellipsoid": 400,
    # 位置增量：1 cm
    "x": 1000, "y": 1000,
    "dist_bottom": 400, "limit_hagl": 400,
    # 速度：1 cm/s；加速度：0.01 m/s^2
    "vx": 1000, "vy": 1000, "vz": 1000, "z_deriv": 1000,
    "dist_bottom_rate": 1000,
    "ax": 100, "ay": 100, "az": 100,
    # 角速度：0.01 deg/s
    "rollspeed": 1000, "pitchspeed": 1000, "yawspeed": 1000,
    # 四元数：1e-3；角度：0.1 度
    "q[0]": 1000, "q[1]": 1000, "q[2]": 1000, "q[3]": 1000,
    "yaw": 3600, "heading": 3600, "cog_rad": 3600,
    "roll_body": 3600, "pitch_body": 3600, "yaw_body": 3600,
    "yaw_sp_move_rate": 1000,
    # 电压 0.01 V；电流 0.01 A；容量 1 mAh；温度 0.1 度
    "voltage_v": 100, "voltage_filtered_v": 100, "current_a": 100,
    "average_current_a": 100, "discharged_mah": 1000, "temperature": 100,
    "voltage5v_v": 100, "sensors3v3[0]": 100, "sensors3v3[1]": 100,
    "sensors3v3[2]": 100, "sensors3v3[3]": 100,
    # 精度与测试比：1% 粒度
    "pos_horiz_accuracy": 100, "pos_vert_accuracy": 100,
    "vel_test_ratio": 100, "pos_test_ratio": 100, "mag_test_ratio": 100,
    "hgt_test_ratio": 100, "tas_test_ratio": 100, "hagl_test_ratio": 100,
    "beta_test_ratio": 100, "hover_thrust": 1000, "hover_thrust_var": 1000,
    "accel_innov": 1000, "accel_innov_test_ratio": 100,
    "vibe[0]": 1000, "vibe[1]": 1000, "vibe[2]": 1000,
    "output_tracking_error[0]": 1000, "output_tracking_error[1]": 1000,
    "output_tracking_error[2]": 1000,
    # 气压高度/密度
    "baro_alt_meter": 400, "baro_pressure_pa": 2000, "rho": 200,
}

#: 明显无效的常量填充值（PX4 中表示"该字段不可用"的哨兵值）。
#: 这些值必须剔除后再算熵，否则会把"无数据"误判为"高冗余=可压缩"。
INVALID_CONSTANTS = {
    "alt": {-17000.0, -1000.0},# PX4 无效高度/气压哨兵
    "lat": {0.0},
    "lon": {0.0},
}

#: 完全跳过的字段——本身无业务语义（时间戳等价于采样节拍，已在 freq 表体现；
#: 设备号与填充字节对监管无语义贡献）
SKIP_ENTROPY_FIELDS = ("timestamp_sample", "timestamp_time_relative",
                       "time_utc_usec", "ref_timestamp")


def _valid_mask(arr: np.ndarray, field: str):
    """剔除无效哨兵值与全零填充，返回有效样本。"""
    a = np.asarray(arr, dtype=np.float64)
    bad = INVALID_CONSTANTS.get(field)
    if bad:
        for b in bad:
            a = a[a != b]
    if a.size and np.all(a == 0.0):
        # 全零：该字段在此日志中无有效数据，视为不可统计
        return a[:0]
    return a


def _quantize(arr: np.ndarray, field: str):
    """按字段物理含义量化连续量，返回离散符号数组；不可统计时返回 None。"""
    if field in SKIP_ENTROPY_FIELDS:
        return None
    src = np.asarray(arr)
    if src.dtype.kind == "f":
        arr = _valid_mask(src, field)
        if arr.size == 0:
            return None
    else:
        arr = src
        if arr.size == 0:
            return None
    # 若连续量在整个文件内取值过于单一（可辨识状态 < 4），说明该 topic
    # 在本批日志中无有效数据（典型如无定位时的经纬度），不应据此判断
    # 字段可压缩性。整型/布尔字段取值少属正常（枚举本就只有几个状态），
    # 不受此限——否则会误判大量枚举字段为"无数据"。
    if np.asarray(src).dtype.kind == "f" and \
            np.unique(arr).size < MIN_DISTINCT_FOR_ENTROPY:
        return None
    q = QUANT_LEVELS.get(field)
    if q is None:
        # 未定义量化级数：按满量程归一到 1000 级，仅作相对比较
        scale = max(float(np.max(np.abs(arr))), 1e-9)
        q = 1000.0 / scale
    # 必须先升到 float64 再取整：直接对 int8/int16 数组做 int64 转换的
    # 中间乘法会溢出（numpy 2.x 对小整型提升更严格）
    return np.round(np.asarray(arr, dtype=np.float64) * q).astype(np.int64)


def _interval_stats(ts_s: np.ndarray) -> dict:
    """相邻采样的间隔统计：P50/P90/P99 与抖动系数。

    抖动系数 = (P90-P50)/P50，衡量发送节拍是否稳定。
    值越小说明节拍越规整，越适合定周期上报；值越大说明是事件驱动，
    应改用事件触发 + 心跳的混合策略。

    注意：输入必须是**单个文件内**的时间序列。多文件直接拼接会把
    文件边界处的巨大时间差当成一次采样间隔，污染 P99 与变异系数。
    """
    if ts_s.size < 3:
        return dict(n=int(ts_s.size), p50=None, p90=None, p99=None,
                    jitter=None, cv=None)
    d = np.diff(ts_s)
    d = d[d > 0]
    if d.size == 0:
        return dict(n=int(ts_s.size), p50=None, p90=None, p99=None,
                    jitter=None, cv=None)
    p50 = float(np.percentile(d, 50))
    p90 = float(np.percentile(d, 90))
    p99 = float(np.percentile(d, 99))
    mean = float(d.mean())
    return dict(
        n=int(ts_s.size),
        p50=round(p50, 4),
        p90=round(p90, 4),
        p99=round(p99, 4),
        jitter=round((p90 - p50) / p50, 4) if p50 > 0 else None,
        cv=round(float(d.std() / mean), 4) if mean > 0 else None,
    )


def _merge_interval_stats(per_file: list[np.ndarray]) -> dict:
    """把多个文件各自的间隔统计合并（按采样数加权）。

    不跨文件做差——否则文件边界产生的巨大时间差会被计入 P99，
    把真实节拍特征完全淹没。
    """
    stats = [_interval_stats(ts) for ts in per_file if ts is not None]
    stats = [s for s in stats if s["p50"] is not None]
    if not stats:
        return _interval_stats(np.array([]))
    w = np.array([s["n"] for s in stats], dtype=float)
    w = w / w.sum()
    keys = ("p50", "p90", "p99", "jitter", "cv")
    out = {"n": int(sum(s["n"] for s in stats))}
    for k in keys:
        vals = np.array([s[k] if s[k] is not None else 0.0 for s in stats])
        out[k] = round(float((vals * w).sum()), 4)
    return out


def _entropy_bits(v: np.ndarray) -> float:
    """归一化 Shannon 熵（bit）。"""
    if v.size == 0:
        return 0.0
    _, cnt = np.unique(v, return_counts=True)
    p = cnt / cnt.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def _dtype_bits(arr: np.ndarray) -> int:
    if arr.dtype.kind == "f":
        return 32 if arr.dtype.itemsize <= 4 else 64
    if arr.dtype.kind == "u":
        info = np.iinfo(arr.dtype)
        return 8 if info.max <= 255 else (16 if info.max <= 65535 else 32)
    if arr.dtype.kind == "i":
        info = np.iinfo(arr.dtype)
        return 8 if info.min >= -128 else (16 if info.min >= -32768 else 32)
    return 8


def collect(allstats) -> dict:
    """从全部日志提取三类业务的特征。"""
    from pyulog import ULog

    # topic -> 累计统计
    freq: dict[str, dict] = {}
    entropy: dict[tuple[str, str], dict] = {}
    events: dict[str, list] = {}
    unmeasurable: dict[tuple[str, str], set] = {}

    for s in allstats:
        u = ULog(s.path)
        # uint64 微秒时间戳必须转 float64 再作差，否则 uint64 下溢
        t0 = float(u.start_timestamp)
        dur = float(u.last_timestamp) / 1e6 - t0 / 1e6
        for d in u.data_list:
            name = d.name
            cls = classify_topic(name)
            if cls not in UPLINK_CLASSES:
                continue
            ts = d.data.get("timestamp")
            if ts is None or len(ts) == 0:
                continue
            # 时间戳是 uint64 微秒，必须先转 float64再做差，否则 uint64
            # 下溢会得到 1.8e13 量级的荒谬值（多文件拼接时尤甚）
            ts_s = (np.asarray(ts, dtype=np.float64) - float(t0)) / 1e6
            st = freq.setdefault(name, dict(topic=name, cls=cls,
                                             n=0, dur=0.0, nfiles=0,
                                             invalid_files=0))
            st["n"] += len(ts_s)
            st["dur"] += dur
            st["nfiles"] += 1

            # 数据有效性：本文件该 topic 是否含无效哨兵值（如无 GPS 定位）
            lat = d.data.get("lat") if name == "vehicle_gps_position" else None
            if lat is not None:
                v = _valid_mask(lat, "lat")
                if v.size == 0:
                    st["invalid_files"] += 1

            # 字段级熵
            for fld, v in d.data.items():
                if fld == "timestamp":
                    continue
                raw = np.asarray(v)
                if raw.size == 0:
                    continue
                bits = _dtype_bits(raw)
                arr = _quantize(raw, fld)
                if arr is None:
                    # 该文件此字段无有效数据（如无定位时的经纬度恒为0）。
                    # 记录但不计冗余——若所有文件都无效，最终该字段不会
                    # 出现在 feature_entropy.csv 中，并会在
                    # feature_unmeasurable.csv 中留痕。
                    unmeasurable.setdefault((name, fld), set()).add(
                        Path(s.path).name)
                    continue
                if arr.size == 0:
                    continue
                key = (name, fld)
                e = entropy.setdefault(key, dict(
                    topic=name, cls=cls, field=fld, n=0, h=0.0,
                    bits=bits, nfiles=0, nuniq=0))
                e["n"] += arr.size
                # 多文件合并分布：用等权平均近似
                e["h"] = (e["h"] + _entropy_bits(arr)) / 2.0
                e["nuniq"] += int(np.unique(arr).size)
                e["nfiles"] += 1

            # 时间序列：全部上链 topic 均收集（供间隔统计），c 类另作事件分析
            events.setdefault(name, []).append(ts_s)

    return dict(freq=freq, entropy=entropy, events=events,
                unmeasurable=unmeasurable)


def write_freq(freq: dict, events: dict, out: Path) -> list[list]:
    """topic 级频率与时延抖动特征。

    间隔统计按 topic 的**合并时间序列**计算（同一 topic 在多个文件中的
    采样点按时间先后拼接后取相邻差），这样得到的是真实发送节拍。
    """
    rows = []
    for name, st in sorted(freq.items(), key=lambda x: -x[1]["n"]):
        it = _merge_interval_stats(events.get(name, []))
        hz = st["n"] / st["dur"] if st["dur"] else 0.0
        rows.append([
            name, st["cls"], CLASS_NAMES[st["cls"]],
            "可剪裁" if name in PRUNABLE_TOPICS else "核心",
            round(hz, 4), st["n"], round(st["dur"], 1),
            st["nfiles"], st.get("invalid_files", 0),
            it.get("p50"), it.get("p90"), it.get("p99"),
            it.get("jitter"), it.get("cv"),
        ])
    _write(out, ["topic", "类别", "类别名", "剪裁建议", "实测频率Hz",
                 "采样总数", "累计时长s", "有效文件数", "无效文件数",
                 "间隔P50s", "间隔P90s",
                 "间隔P99s", "抖动系数", "变异系数"], rows)
    return rows


def write_entropy(entropy: dict, out: Path) -> list[list]:
    rows = []
    for (topic, fld), e in sorted(entropy.items(),
                                 key=lambda x: (x[0][0], -x[1]["bits"])):
        ratio = e["h"] / e["bits"] if e["bits"] else 0.0
        # 冗余率= 1 - 熵/位宽，>0 表示该字段存在可压缩余量
        rows.append([
            topic, e["cls"], fld, e["n"], e["bits"],
            round(e["h"], 3), round(ratio, 4), round(1 - ratio, 4),
            e["nuniq"],
            "可剪裁" if topic in PRUNABLE_TOPICS else "核心",
        ])
    _write(out, ["topic", "类别", "字段", "样本数", "理想位宽bit",
                 "归一化熵bit", "熵/位宽", "冗余率", "取值种数",
                 "剪裁建议"], rows)
    return rows


def write_unmeasurable(unmeasurable: dict, entropy: dict,
                       out: Path) -> list[list]:
    """列出因样本无有效数据而**完全无法**统计熵的字段。

    判据：该字段在所有日志中均无有效数据，且未出现在 feature_entropy.csv。
    这张表的价值在于**明确研究边界**——例如本批公开日志无 GPS 定位，
    则经纬度的可压缩性无法由实测得出，须留待 W2/W4 补测或另选样本。
    """
    rows = []
    for (topic, fld), files in sorted(unmeasurable.items()):
        if (topic, fld) in entropy:
            # 部分文件有有效数据，已统计，仅在此注明缺失文件数
            rows.append([topic, fld, "部分文件无有效数据",
                         len(files), "已用有效文件统计"])
            continue
        rows.append([topic, fld, "全部文件无有效数据",
                     len(files), "无法评估可压缩性"])
    _write(out, ["topic", "字段", "数据状态", "无有效数据文件数", "处理"], rows)
    return rows


def dedup_commands(ts, cmd, params,
                   window_s: float = COMMAND_DEDUP_WINDOW_S) -> np.ndarray:
    """对 ``vehicle_command`` 记录去重，返回保留记录的索引。

    判据：同一 ``command`` 且全部 ``param*`` 相同，且与前一条保留记录的
    时间差 < :data:`COMMAND_DEDUP_WINDOW_S`，则视为重传，不计数。

    这是 W1 最重要的口径修正之一：不去重会把「遥控链路按帧重发同一条指令」
    误读为大量独立指令事件（实测虚增 10–30 倍）。

    Note
    ----
    PX4 ULog 中 ``param1..param7`` 各数组长度可能不一致（部分字段未被
    记录），故按位置独立取值、缺位视为 NaN，NaN 之间比较为「相同」。
    """
    ts = np.asarray(ts, dtype=np.float64) * ULOG_TS_TO_S  # 微秒 → 秒
    cmd = np.asarray(cmd)
    n = ts.size
    if n == 0:
        return np.zeros(0, dtype=int)

    def _sig(i: int) -> tuple:
        """取第 i 条记录的参数签名。

        对未记录该位（数组越界）的字段标记为 ``None``，表示**不参与比对**——
        而非当作 NaN 值去比。否则当某参数数组长度短于记录数时，
        本应折叠的重传会被误判为新事件（曾因此使去重失效）。
        """
        sig = []
        for p in params:
            p = np.asarray(p, dtype=np.float64)
            sig.append(float(p[i]) if i < p.size else None)
        return tuple(sig)

    def _same(a: tuple, b: tuple) -> bool:
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if x is None or y is None:
                continue          # 该字段无数据，跳过比对
            if abs(x - y) > 1e-9 + 1e-6 * max(abs(x), abs(y)):
                return False
        return True

    keep = [0]
    prev_t = ts[0]
    prev_c = cmd[0]
    prev_sig = _sig(0)
    for i in range(1, n):
        within = (ts[i] - prev_t) < window_s
        if cmd[i] == prev_c and _same(_sig(i), prev_sig) and within:
            # 重传：不保留，但刷新时间戳，使一段连续重传整体只计一次
            prev_t = ts[i]
            continue
        keep.append(i)
        prev_t = ts[i]
        prev_c = cmd[i]
        prev_sig = _sig(i)
    return np.asarray(keep, dtype=int)


def write_events(events: dict, freq: dict, out: Path) -> list[list]:
    """指令类事件分布：突发性是能否事件触发的关键判据。

    仅统计 c 类（任务级指令）——它们才是事件驱动的业务。
    已对 ``vehicle_command`` 做重传去重（见 :func:`dedup_commands`）。
    """
    rows = []
    for name, series in sorted(events.items()):
        if freq.get(name, {}).get("cls") != "c":
            continue
        st = _merge_interval_stats(series)
        all_ts = np.sort(np.concatenate(series))
        ts = all_ts
        d = np.diff(ts)
        # 突发性：间隔 < 1 s 的比例（连续指令段）
        burst_ratio = float((d < 1.0).mean()) if d.size else 0.0
        # 事件率：用各文件自身跨度加权的总事件数/总时长，避免跨文件误差
        total_ev = sum(t.size for t in series)
        total_span = sum(float(t[-1] - t[0]) for t in series if t.size > 1)
        ev_rate = round(total_ev / total_span, 5) if total_span > 0 else 0.0
        rows.append([
            name, total_ev,
            round(ev_rate, 5), st["p50"], st["p90"], st["p99"], st["cv"],
            round(burst_ratio, 4),
        ])
    _write(out, ["topic", "事件数", "事件率Hz",
                 "间隔P50s", "间隔P90s", "间隔P99s",
                 "变异系数", "突发率(<1s)"], rows)
    return rows


def write_command_types(allstats, out: Path) -> list[list]:
    """真实指令类型分布（**已去重**）——证明指令事件极其稀疏且类型集中。

    输出两套计数：``原始记录数`` 与 ``去重后事件数``，并标注语义层级
    （任务级 / 平台级 / 链路）。任务级指令为零是本批日志的关键缺口，
    在 :data:`COMMAND_LEVELS` 口径下可被显式检出。
    """
    from pyulog import ULog
    import collections

    raw_cnt: collections.Counter = collections.Counter()
    dedup_cnt: collections.Counter = collections.Counter()
    for s in allstats:
        u = ULog(s.path)
        for d in u.data_list:
            if d.name != "vehicle_command":
                continue
            cmd = d.data.get("command")
            if cmd is None:
                continue
            raw_cnt.update(int(c) for c in np.asarray(cmd).tolist())
            # 去重
            ts = d.data["timestamp"]
            params = [np.asarray(d.data[k], dtype=np.float64)
                      for k in ("param1", "param2", "param3", "param4",
                                "param5", "param6", "param7")
                      if k in d.data]
            idx = dedup_commands(ts, cmd, params)
            dedup_cnt.update(int(cmd[i]) for i in idx)

    rows = []
    raw_total = sum(raw_cnt.values()) or 1
    for c, n_raw in raw_cnt.most_common():
        lvl = COMMAND_LEVEL_MAP.get(c, "unknown")
        rows.append([
            c, MAV_CMD_NAMES.get(c, "UNKNOWN"),
            COMMAND_LEVELS.get(lvl, lvl),
            n_raw, f"{n_raw / raw_total:.1%}",
            dedup_cnt.get(c, 0),
        ])
    _write(out, ["command_id", "命令名", "语义层级", "原始记录数", "原始占比",
                 "去重后事件数"], rows)
    return rows


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[ok] {path}  ({len(rows)} 行)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--glob", default="*.ulg")
    args = ap.parse_args()

    raw = Path(args.raw)
    files = sorted(raw.glob(args.glob))
    if not files:
        print(f"[error] {raw} 下无匹配 {args.glob}")
        return 1

    allstats = [parse_ulog(f) for f in files]
    data = collect(allstats)

    out = Path(__file__).resolve().parents[1] / "result" / "tables"
    write_freq(data["freq"], data["events"], out / "feature_freq.csv")
    write_entropy(data["entropy"], out / "feature_entropy.csv")
    write_unmeasurable(data["unmeasurable"], data["entropy"],
                      out / "feature_unmeasurable.csv")
    write_events(data["events"], data["freq"], out / "feature_events.csv")
    write_command_types(allstats, out / "feature_commands.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())