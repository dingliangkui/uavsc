"""ULog 解析后端测试（W1.3）。

真实样本位于 ``data/raw/*.ulg``（用户提供的公开 PX4 日志）。
样本缺失时本模块整体 skip，不影响 MAVLink 侧测试。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from uavsc.ulogparse import (CLASS_NAMES, TOPIC_CLASS_MAP, classify_topic,
                             parse_ulog, topic_hz_mean)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
ULGS = sorted(RAW.glob("*.ulg"))

pytestmark = pytest.mark.skipif(not ULGS, reason="data/raw 下无真实 ULog 样本")


@pytest.fixture(scope="module")
def allstats():
    return [parse_ulog(p) for p in ULGS]


@pytest.fixture(scope="module")
def stats(allstats):
    """取第一个日志；样本集内各文件 topic 覆盖不同，均可解析。"""
    return allstats[0]


@pytest.fixture(scope="module")
def gps_stats(allstats):
    """取任一含位置上报 topic 的日志。

    部分日志（如纯 SITL 悬停）无GPS 话题，故不能假定首个文件必然包含。
    """
    for s in allstats:
        if "vehicle_gps_position" in s.topic_fields:
            return s
    pytest.skip("样本中无含vehicle_gps_position 的日志")


def test_duration_positive(stats):
    assert stats.duration_s > 0


def test_business_topics_present(stats):
    """三类业务都应能从真实 PX4 日志中识别出topic。"""
    assert set(stats.per_class_counts) >= {"c", "s", "t"}


def test_command_topic_is_class_c(stats):
    """指令类必须包含 vehicle_command——C1 硬保障对象。"""
    assert stats.per_class_counts.get("c", 0) > 0
    assert "vehicle_command" in stats.topic_fields


def test_gps_topic_is_class_s(gps_stats):
    """监管类必须能识别出位置上报 topic。"""
    assert "vehicle_gps_position" in gps_stats.topic_fields
    assert classify_topic("vehicle_gps_position") == "s"


def test_unmapped_topic_is_other():
    assert classify_topic("no_such_topic_xyz") == "other"


def test_class_map_covers_uplink_classes():
    """上链业务类别恰为 c/s/t；onboard 为不上链的独立口径。"""
    from uavsc.ulogparse import UPLINK_CLASSES

    assert set(UPLINK_CLASSES) == {"c", "s", "t"}
    assert set(TOPIC_CLASS_MAP.values()) <= set(UPLINK_CLASSES) | {"onboard"}
    assert set(CLASS_NAMES) == set(UPLINK_CLASSES) | {"onboard"}


def test_raw_sensor_streams_are_onboard_not_uplink():
    """原始传感器采样必须归 onboard，不得计入星地链路需求。

    这是 2026-10-10 口径修正的核心不变量：``sensor_combined`` 等数据
    在机载闭环消费，从不外传，早期版本误计入 t 类导致需求虚高。
    """
    for topic in ("sensor_combined", "sensor_accel", "sensor_gyro",
                  "sensor_baro", "sensor_mag", "optical_flow",
                  "distance_sensor"):
        assert classify_topic(topic) == "onboard", topic
    for topic in ("vehicle_angular_velocity", "vehicle_angular_acceleration",
                  "vehicle_acceleration"):
        assert classify_topic(topic) == "onboard", topic


def test_no_payload_topic_in_samples(allstats):
    """真实样本中不含载荷类 topic——t 类重定义为平台状态的直接依据。

    若未来换用含载荷的日志，此断言失败即为提示：应把载荷 topic 重新
    纳入 t 类并复核最小充分集定义。
    """
    keywords = ("camera", "payload", "object", "target", "track",
                "lidar", "gimbal", "vision")
    hits = [t for s in allstats for t in s.topic_fields
            if any(k in t.lower() for k in keywords)]
    assert hits == [], f"样本中出现载荷类 topic：{hits}"


def test_t_class_topics_are_low_rate(allstats):
    """t 类为平台状态语义，实测频率须远低于机载原始流（≤ 10 Hz）。"""
    from uavsc.ulogparse import topic_hz_mean

    for t in ("estimator_status", "telemetry_status", "system_power",
              "battery_status"):
        if any(t in s.topic_fields for s in allstats):
            assert topic_hz_mean(allstats, t) <= 10.0, t


def test_all_bits_positive(stats):
    """净荷字节必须为正，否则统计链路有bug。"""
    assert stats.total_samples > 0
    for cls, b in stats.per_class_bytes.items():
        assert b > 0, f"{cls} 类净荷为 0"


def test_raw_rate_exceeds_max_tier(stats):
    """核心论断前提：全量上报远超2400 bps 最高档位。

    若此断言失败，通常意味着日志内容异常或分类口径被改坏。
    """
    assert stats.class_bps("s") > 2400


def test_topic_hz_mean_matches_single_file(gps_stats):
    h = topic_hz_mean([gps_stats], "vehicle_gps_position")
    assert h == pytest.approx(gps_stats.per_topic_hz["vehicle_gps_position"],
                              rel=1e-6)


def test_topic_bps_mean_is_duration_normalized(allstats):
    """跨文件聚合的合计码率须等于按总时长归一后的实测值（不可按文件求和）。"""
    from uavsc.ulogparse import classify_topic, topic_bps_mean

    tb = topic_bps_mean(allstats)
    total_bps = sum(v for t, v in tb.items() if classify_topic(t) != "other")
    dur = sum(s.duration_s for s in allstats)
    measured = (sum(sum(s.per_class_bytes.values()) for s in allstats)
                * 8 / dur)
    assert total_bps == pytest.approx(measured, rel=1e-9)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_ulog(RAW / "definitely_not_here.ulg")


def test_parse_rate_is_one(stats):
    assert stats.parse_rate == 1.0

def test_semantic_strategies_are_monotonic():
    """S0 ≥ S1 > S2：裁剪必降码率，重编码+降频须再降。

    这是 W1.3 的核心可证伪断言——若提炼策略反而抬高码率，
    说明最小充分集或缩放系数定义有误。
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    rows = m.semantic_budget(sts)
    s0, s1, s2 = float(rows[0][5]), float(rows[1][5]), float(rows[2][5])
    assert s0 > s1 > s2 > 0


def test_s0_equals_measured_total():
    """S0 基线必须严格等于实测上链合计码率，否则两张表口径不一致。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    rows = m.semantic_budget(sts)
    # class_bps 末两行为 onboard 与 all；all 才是上链合计
    cb = m.class_bps(sts)
    all_row = next(r for r in cb if r[0] == "all")
    assert float(rows[0][5]) == pytest.approx(float(all_row[3]), rel=1e-6)


def test_onboard_excluded_from_uplink_budget():
    """onboard 类不得计入 S0 上链合计。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    cb = m.class_bps(sts)
    onb = next((r for r in cb if r[0] == "onboard"), None)
    assert onb is not None, "onboard 行缺失，机载内部流未单列"
    assert onb[3] > 0, "onboard 净荷为0"


def test_c_class_is_split_into_three_levels():
    """class_bps 必须把 c 类拆成 c::task / c::platform / c::control 三行。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    cb = m.class_bps(sts)
    keys = {r[0] for r in cb}
    for lvl in ("c::task", "c::platform", "c::control"):
        assert lvl in keys, f"{lvl} 行缺失，c 类三层分解未生效"
    ctrl = next(r for r in cb if r[0] == "c::control")
    assert ctrl[4] == "—", "控制内环不应计入占比（不上链）"


def test_c_uplink_row_excludes_control():
    """c 类主行（可上链）应严格小于三层之和（控制内环被剔除）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    cb = m.class_bps(sts)
    uplink = next(r for r in cb if r[0] == "c")
    lvls = {r[0]: float(r[3]) for r in cb if r[0].startswith("c::")}
    total = sum(lvls.values())
    assert float(uplink[3]) < total, "c 类可上链未剔除控制内环"
    assert float(uplink[3]) == pytest.approx(
        lvls["c::task"] + lvls["c::platform"], rel=1e-6)


def test_all_row_excludes_control_from_c():
    """上链合计里的 c 分量必须只含可上链两层。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    cb = m.class_bps(sts)
    c_uplink = float(next(r for r in cb if r[0] == "c")[3])
    s = float(next(r for r in cb if r[0] == "s")[3])
    t = float(next(r for r in cb if r[0] == "t")[3])
    all_bps = float(next(r for r in cb if r[0] == "all")[3])
    assert all_bps == pytest.approx(c_uplink + s + t, rel=1e-3), \
        "上链合计不等于 c(可上链)+s+t，控制内环可能被误计入"


def test_semantic_budget_has_inner_loop_column():
    """semantic_budget 必须单列控制内环，且 c 列不含内环。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    sts = [parse_ulog(p) for p in ULGS]
    rows = m.semantic_budget(sts)
    for r in rows:
        assert len(r) == 7, f"semantic_budget 行宽 {len(r)}，缺控制内环列"
        assert float(r[6]) > 0, "控制内环列应为正值（c 类确有内环量）"


def test_classification_revisions_are_list():
    """classification_revision 必须持久为 list，否则 --semantic-set 会丢历史。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ulog_stats", Path(__file__).resolve().parents[1] / "scripts" / "ulog_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    doc = m.build_semantic_set([parse_ulog(p) for p in ULGS])
    cr = doc["classification_revision"]
    assert isinstance(cr, list), "classification_revision 退化为 dict，历史记录会丢失"
    assert len(cr) >= 3, f"修正记录仅 {len(cr)} 条，应含 t 类重定义 + c 类两层修正"
    rounds = [r.get("round") for r in cr]
    assert rounds == sorted(r for r in rounds if r is not None), \
        "修正记录未按 round 升序"
