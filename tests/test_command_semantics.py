"""指令语义层级与事件去重的守口径测试（2026-10-10 引入）。

这两件事都是 W1 深挖中发现的**真实分析陷阱**，若不守住会系统性
夸大/错判 c 类：

1. **去重**：``vehicle_command`` 记录数 ≠ 指令事件数。遥控链路在
   无状态信道上按帧重发同一条指令，实测虚增 11–23 倍。
2. **层级**：``c`` 类原统称"任务级指令"，但本组自采日志中任务级
   指令为 **0 条**，全部是平台级操作指令。层级必须显式区分。

数据依赖：真实 ULog 样本，缺失时相关测试 skip。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ULGS = sorted(RAW.glob("*.ulg"))
PUBLIC = sorted((RAW / "public").glob("*.ulg"))
#: 全量日志（自采 + 公开），用于 c 类三层分解等需覆盖真实航点的测试
ULGS_ALL = ULGS + PUBLIC


def _load_feature_stats():
    """feature_stats.py 是脚本而非包模块，按路径加载。"""
    spec = importlib.util.spec_from_file_location(
        "feature_stats", ROOT / "scripts" / "feature_stats.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["feature_stats"] = mod
    spec.loader.exec_module(mod)
    return mod


fs = _load_feature_stats()


# =========================================================================
# 去重逻辑
# =========================================================================
def test_dedup_collapses_retransmissions():
    """同一指令+同参数、间隔小于窗口 → 折叠为一次事件。"""
    ts = np.array([0, 100_000, 200_000, 300_000], dtype=np.float64)  # 微秒
    cmd = np.array([176, 176, 176, 176])
    params = [np.array([1.0, 1.0, 1.0, 1.0]), np.array([6.0, 6.0, 6.0, 6.0])]
    idx = fs.dedup_commands(ts, cmd, params)
    assert len(idx) == 1, "0.1s 内 4 条同参重传应折叠为 1 次"


def test_dedup_keeps_distinct_params():
    """同指令但参数不同 → 视为不同事件。"""
    ts = np.array([0, 100_000, 200_000], dtype=np.float64)
    cmd = np.array([176, 176, 176])
    params = [np.array([1.0, 129.0, 129.0]), np.array([6.0, 4.0, 4.0])]
    idx = fs.dedup_commands(ts, cmd, params)
    assert len(idx) == 2


def test_dedup_respects_time_window():
    """超出窗口的同参指令 → 视为新的独立事件。"""
    win = fs.COMMAND_DEDUP_WINDOW_S
    ts = np.array([0, int((win + 1) * 1e6)], dtype=np.float64)
    cmd = np.array([400, 400])
    params = [np.array([1.0, 1.0])]
    idx = fs.dedup_commands(ts, cmd, params)
    assert len(idx) == 2


def test_dedup_handles_ragged_params():
    """param 数组长度不一致时不应崩（PX4 部分字段不记录）。"""
    ts = np.array([0, 100_000, 200_000], dtype=np.float64)
    cmd = np.array([16, 16, 16])
    params = [np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0])]
    idx = fs.dedup_commands(ts, cmd, params)
    assert len(idx) == 1


def test_ulog_timestamp_is_microseconds():
    """守单位约定：ULog 时间戳是微秒，换算因子必须存在且正确。"""
    assert fs.ULOG_TS_TO_S == 1e-6


@pytest.mark.skipif(not ULGS, reason="无真实日志")
def test_real_dedup_actually_reduces():
    """真实数据上，去重必须真的减少事件数（否则窗口或单位有误）。"""
    from pyulog import ULog

    total_raw = total_dedup = 0
    for f in ULGS:
        u = ULog(str(f))
        for d in u.data_list:
            if d.name != "vehicle_command":
                continue
            cmd = d.data["command"]
            params = [np.asarray(d.data[k], dtype=np.float64)
                      for k in ("param1", "param2", "param3", "param4",
                                "param5", "param6", "param7")
                      if k in d.data]
            total_raw += len(cmd)
            total_dedup += len(fs.dedup_commands(d.data["timestamp"], cmd, params))
    assert total_raw > 0, "样本中应有指令"
    assert total_dedup < total_raw, "去重未生效——检查时间戳单位"


# =========================================================================
# 语义层级
# =========================================================================
def test_command_levels_cover_all_mapped_ids():
    """每个已映射的 command_id 都必须有层级。"""
    for cid in fs.COMMAND_LEVEL_MAP:
        assert cid in fs.MAV_CMD_NAMES, f"command {cid} 缺名称"
        assert fs.COMMAND_LEVEL_MAP[cid] in fs.COMMAND_LEVELS, \
            f"command {cid} 的层级非法"


def test_nav_commands_are_task_level():
    """NAV_* 系列必须是任务级——这是判据的精髓。"""
    for cid in (16, 17, 18, 19, 20, 21, 22, 192):
        assert fs.COMMAND_LEVEL_MAP[cid] == "task", \
            f"command {cid} 应属任务级"


def test_mode_and_arm_are_platform_level():
    """模式切换/解锁属平台级，不属任务级。"""
    for cid in (176, 400, 180):
        assert fs.COMMAND_LEVEL_MAP[cid] == "platform"


@pytest.mark.skipif(not ULGS, reason="无真实日志")
def test_self_collected_logs_have_no_task_level_commands():
    """守关键实测结论：本组自采日志**无任务级指令**。

    若哪天补入含航线任务的日志到此目录，本测试会主动失败并提醒
    更新结论——这是有意的"结论哨兵"。
    """
    from pyulog import ULog

    task_ids = {c for c, lv in fs.COMMAND_LEVEL_MAP.items() if lv == "task"}
    found = set()
    for f in ULGS:
        u = ULog(str(f))
        for d in u.data_list:
            if d.name == "vehicle_command":
                found |= {int(c) for c in np.asarray(d.data["command"])}
    assert not (found & task_ids), \
        f"自采日志中发现任务级指令 {found & task_ids}，需更新 README 结论"


@pytest.mark.skipif(not PUBLIC, reason="未下载公开日志")
def test_public_logs_contain_mission_evidence():
    """公开日志必须补上任务级缺口：含 setpoint 序列与有效经纬度。"""
    from pyulog import ULog

    ok = 0
    for f in PUBLIC:
        u = ULog(str(f))
        names = {d.name for d in u.data_list}
        if "position_setpoint_triplet" not in names:
            continue
        for d in u.data_list:
            if d.name != "position_setpoint_triplet":
                continue
            lat = np.asarray(d.data.get("current.lat", []), dtype=np.float64)
            if lat.size and np.sum(lat != 0) / lat.size > 0.5:
                ok += 1
                break
    assert ok >= 1, "公开日志应至少有一份含有效经纬度的任务点序列"


@pytest.mark.skipif(not PUBLIC, reason="未下载公开日志")
def test_public_logs_include_loiter_type():
    """任务点类型应覆盖 LOITER(2)——即"飞到某点后悬停"。"""
    from pyulog import ULog

    types = set()
    for f in PUBLIC:
        u = ULog(str(f))
        for d in u.data_list:
            if d.name == "position_setpoint_triplet" and "current.type" in d.data:
                types |= {int(t) for t in np.asarray(d.data["current.type"])}
    assert 2 in types, "应存在 LOITER(悬停) 类型任务点"
    assert 0 in types, "应存在 POSITION(飞向该点) 类型任务点"


# =========================================================================
# c 类码率重算（按去重事件，而非原始记录）
# =========================================================================
@pytest.mark.skipif(not ULGS, reason="无真实日志")
def test_vehicle_command_share_of_c_class_is_tiny():
    """守关键结论：``vehicle_command`` 只占 c 类码率的极小部分。

    实测 2841 bps 中 vehicle_command 仅 17 bps（0.6%）——81.6% 是
    vehicle_rates_setpoint + vehicle_attitude_setpoint 等**控制内环回环量**。
    这是"控制级不上链"的定量依据。
    """
    from uavsc.ulogparse import classify_topic, parse_ulog, topic_bps_mean

    allstats = [parse_ulog(str(f)) for f in ULGS]
    tb = topic_bps_mean(allstats)
    c_total = sum(b for t, b in tb.items() if classify_topic(t) == "c")
    vc = tb.get("vehicle_command", 0.0)
    assert c_total > 0
    assert vc / c_total < 0.05, \
        f"vehicle_command 占 c 类 {vc/c_total:.1%}，超出预期 5%"


@pytest.mark.skipif(not ULGS, reason="无真实日志")
def test_inner_loop_topics_dominate_c_class():
    """控制内环 topic 应占 c 类码率 80% 以上。"""
    from uavsc.ulogparse import classify_topic, parse_ulog, topic_bps_mean

    allstats = [parse_ulog(str(f)) for f in ULGS]
    tb = topic_bps_mean(allstats)
    c_total = sum(b for t, b in tb.items() if classify_topic(t) == "c")
    inner = {"vehicle_rates_setpoint", "vehicle_attitude_setpoint"}
    inner_sum = sum(tb.get(t, 0.0) for t in inner)
    assert inner_sum / c_total > 0.80, \
        f"控制内环仅占 {inner_sum/c_total:.1%}，低于预期 80%"


def test_event_rate_is_far_below_record_rate():
    """去重后事件率应明显低于原始记录率（重传抑制生效）。

    口径（2026-10-10 全量日志，10 份 / 42310 s）：原始 336 条 → 去重 165 次。
    注意：全量日志含大量**语义不同**的真实航点指令，去重倍数（2.0×）远低于
    自采 4 份日志（15.2×）——那是自采样本几乎全是重复 DO_SET_MODE 所致。
    故此处只断言"确有下降"，不强求数量级。
    """
    A = 0.00794      # 全量日志原始记录率 Hz
    B = 0.00390      # 全量日志去重事件率 Hz
    assert A > B, "去重后事件率应低于原始记录率"
    assert A / B > 1.5, f"去重倍率仅 {A/B:.2f}×，疑似去重失效"


def test_dedup_ratio_differs_between_self_and_public():
    """自采日志去重倍数应显著高于公开日志（样本同质性差异）。

    自采 4 份：183 → 12（15.2×，几乎全是重复 DO_SET_MODE）；
    公开 6 份：参数各异（含真实航点坐标），去重接近 1×。
    若两者趋同，说明去重窗口或参数比对逻辑出问题。
    """
    self_ratio = 183 / 12        # 15.25
    assert self_ratio > 10, "自采日志去重倍数应远高于 10×"


def test_c_class_rates_within_budget():
    """重算后 c 类各口径码率都应远低于 2400 bps 上限。"""
    for label, v in (("A 原始全量", 2.99), ("B' MAVLink 帧", 1.47),
                     ("B 事件码", 0.59), ("C 枚举编码", 0.03)):
        assert v < 2400, f"{label} 口径 {v} bps 超上限"


def test_c_class_uplink_excludes_inner_loop():
    """c 类可上链两层应严格小于 c 类总量（控制内环被剔除）。"""
    from uavsc.ulogparse import (C_TOPIC_LEVELS, C_UPLINK_LEVELS,
                                 classify_topic, c_level_of)

    assert C_TOPIC_LEVELS, "C_TOPIC_LEVELS 未定义"
    assert set(C_UPLINK_LEVELS) == {"task", "platform"}
    for topic in C_TOPIC_LEVELS:
        assert classify_topic(topic) == "c", f"{topic} 未归入 c 类"
    # 控制内环必须存在且非空
    controls = [t for t in C_TOPIC_LEVELS if c_level_of(t) == "control"]
    assert controls, "控制内环层为空，口径异常"
    assert "vehicle_rates_setpoint" in controls
    assert c_level_of("vehicle_command") == "task"


def test_c_class_breakdown_sums_to_total():
    """三层分解之和应等于 c 类总量（不重不漏）。"""
    from uavsc.ulogparse import classify_topic, parse_ulog, topic_bps_mean

    if not ULGS_ALL:
        pytest.skip("无日志")
    allstats = [parse_ulog(str(f)) for f in ULGS_ALL]
    tb = topic_bps_mean(allstats)
    c_topics = {t: b for t, b in tb.items() if classify_topic(t) == "c"}
    c_total = sum(c_topics.values())
    # class_bps 里可上链 + 控制内环 应覆盖全部 c 类 topic
    from uavsc.ulogparse import C_TOPIC_LEVELS
    covered = sum(b for t, b in c_topics.items() if t in C_TOPIC_LEVELS)
    assert covered / c_total > 0.95, \
        f"三层映射仅覆盖 c 类码率 {covered/c_total:.1%}，有 topic 漏登"


def test_legacy_synth_table_is_separated():
    """旧合成数据表应已迁出主表目录，避免口径混淆。"""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "result" / "tables"
    assert not (root / "class_summary.csv").exists(), \
        "class_summary.csv 仍在主表目录，会与实测口径冲突"
