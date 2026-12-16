"""W2.6 三类业务流量模型测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsc.traffic.generator import (GB46750_REPORT_PERIOD_S,
                                     W1_COMMAND_CLUSTER_PEAK_HZ,
                                     W1_COMMAND_EVENT_RATE_HZ,
                                     CommandTrafficConfig, ReportTrafficConfig,
                                     TaskTrafficConfig, TrafficConfig,
                                     TrafficGenerator, generate_command_events,
                                     generate_report_events,
                                     generate_task_events, interval_stats)

PARAMS = Path(__file__).resolve().parents[1] / "params"
DURATION = 7200.0        # 2 h，保证 c 类有足够事件用于统计


@pytest.fixture(scope="module")
def gen() -> TrafficGenerator:
    return TrafficGenerator(TrafficConfig.from_yaml(PARAMS / "traffic.yaml"),
                            seed=20261012)


def test_w1_anchor_values_are_recorded():
    """W1 实测锚点必须与 memory 中一致（防止参数漂移）。"""
    assert W1_COMMAND_EVENT_RATE_HZ == pytest.approx(0.0039, abs=1e-6)
    assert W1_COMMAND_CLUSTER_PEAK_HZ == pytest.approx(95.0)
    assert GB46750_REPORT_PERIOD_S == pytest.approx(1.0)


def test_command_event_rate_matches_w1(gen):
    """c 类长期事件率须接近 W1 实测 0.0039 Hz。"""
    ev = gen.generate(DURATION)["c"]
    st = interval_stats(ev, DURATION)
    rel = abs(st["rate_hz"] - W1_COMMAND_EVENT_RATE_HZ) / W1_COMMAND_EVENT_RATE_HZ
    assert rel < 0.35, f"c 类事件率 {st['rate_hz']:.5f} 偏离 W1 锚点 {rel:.0%}"


def test_command_traffic_has_bursts(gen):
    """c 类必须呈现突发：短窗峰值率应远高于长期均值。"""
    ev = gen.generate(DURATION)["c"]
    st = interval_stats(ev, DURATION)
    assert st["peak_rate_hz_1s"] > st["rate_hz"] * 20, \
        "未体现出突发特性（峰值应远高于均值）"
    # 间隔分布应重尾：P99 远大于 P50
    assert st["gap_p99_s"] > st["gap_p50_s"] * 5


def test_report_traffic_is_strictly_periodic(gen):
    """s 类监管报送必须是严格 1 Hz 周期（GB 46750）。"""
    ev = gen.generate(DURATION)["s"]
    gaps = np.diff(ev)
    assert np.allclose(gaps, 1.0, atol=1e-9)
    st = interval_stats(ev, DURATION)
    assert st["rate_hz"] == pytest.approx(1.0, rel=1e-6)


def test_task_traffic_contains_heartbeat(gen):
    """t 类须含低频心跳（默认 0.2 Hz）叠加事件。"""
    ev = gen.generate(DURATION)["t"]
    st = interval_stats(ev, DURATION)
    # 心跳 0.2 Hz + 事件 0.5 Hz ≈ 0.7 Hz
    assert 0.6 < st["rate_hz"] < 0.8, f"t 类速率 {st['rate_hz']:.2f} Hz 偏离预期"


def test_zero_duration_returns_empty():
    """零时长须返回空序列而非报错。"""
    rng = np.random.default_rng(0)
    assert generate_command_events(0.0, CommandTrafficConfig(), rng).size == 0
    assert generate_report_events(0.0, ReportTrafficConfig(), rng).size == 0
    assert generate_task_events(0.0, TaskTrafficConfig(), rng).size == 0


def test_generator_is_reproducible():
    """同种子的流量序列必须逐点一致。"""
    cfg = TrafficConfig.from_yaml(PARAMS / "traffic.yaml")
    a = TrafficGenerator(cfg, seed=7).generate(DURATION)["c"]
    b = TrafficGenerator(cfg, seed=7).generate(DURATION)["c"]
    c = TrafficGenerator(cfg, seed=8).generate(DURATION)["c"]
    assert np.allclose(a, b)
    assert a.size != c.size or not np.allclose(a, c)


def test_w1_consistency_report(gen):
    """一致性报告须包含 c 类率与峰值的模型值/实测值对照。"""
    r = gen.w1_consistency(DURATION)
    for k in ("c_rate_model_hz", "c_rate_w1_hz", "c_rate_rel_err",
              "c_peak_model_hz", "c_peak_w1_hz", "s_period_ok"):
        assert k in r
    assert r["s_period_ok"] is True


def test_profile_table_covers_three_classes(gen):
    """画像表须覆盖 c/s/t 三类且带名称。"""
    rows = gen.profile_table(DURATION)
    assert {r["biz_class"] for r in rows} == {"c", "s", "t"}
    for r in rows:
        assert r["name"]
        assert r["rate_hz"] >= 0.0


def test_traffic_config_loads_from_yaml():
    """配置须能正确加载且值符合 YAML。"""
    cfg = TrafficConfig.from_yaml(PARAMS / "traffic.yaml")
    assert cfg.report.period_s == pytest.approx(1.0)
    assert cfg.command.event_rate_hz == pytest.approx(W1_COMMAND_EVENT_RATE_HZ)
    assert cfg.task.heartbeat_period_s == pytest.approx(5.0)
