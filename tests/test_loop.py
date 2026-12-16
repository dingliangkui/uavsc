"""W3.2 双向链路闭环测试。"""

from __future__ import annotations

import pytest

from uavsc import metrics as M
from uavsc.distortion.bit_level import BitDistortionConfig
from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link


@pytest.fixture(scope="module")
def link():
    return load_frozen_link()


def test_baseline_loop_confirms_commands(link):
    """无失真时闭环应正常确认绝大多数指令。"""
    r = ClosedLoop(link, cfg=LoopConfig(), seed=1).run(300.0)
    assert r["n_commands_sent"] > 0
    assert r["n_commands_confirmed"] > 0
    m = M.compute_all(r["commands"], r["telemetry"], r["reports"], 300.0)
    assert m["command_success_rate"] > 0.5
    assert m["closed_loop_period_ms_mean"] > 0.0


def test_semantic_offset_dominates_quantization(link):
    """语义偏移（200 m）造成的配准误差应远大于高位宽量化。"""
    r1 = ClosedLoop(link, cfg=LoopConfig(
        sem_downlink=("waypoint_offset",)), seed=1).run(300.0)
    m1 = M.compute_all(r1["commands"], r1["telemetry"], r1["reports"], 300.0)
    r2 = ClosedLoop(link, cfg=LoopConfig(
        bit=BitDistortionConfig(quant_bits=10)), seed=1).run(300.0)
    m2 = M.compute_all(r2["commands"], r2["telemetry"], r2["reports"], 300.0)
    assert m1["waypoint_error_m_mean"] > 50.0
    assert m2["waypoint_error_m_mean"] < 10.0


def test_bit_loss_recovers_by_retry(link):
    """比特级丢包可由重传恢复（对比语义失真不可恢复）。"""
    r = ClosedLoop(link, cfg=LoopConfig(
        bit=BitDistortionConfig(loss_prob=0.3)), seed=1).run(300.0)
    assert r["n_commands_confirmed"] > 0


def test_mode_confusion_blocks_mission(link):
    """模式误切换使任务无法推进（确认数塌陷）。"""
    r = ClosedLoop(link, cfg=LoopConfig(
        sem_downlink=("mode_confusion",)), seed=1).run(300.0)
    assert r["n_commands_confirmed"] == 0


def test_link_outage_degrades_report_compliance(link):
    """L(t) 固有切换中断会使报送间隔达标率 < 1（失联可观测）。"""
    r = ClosedLoop(link, cfg=LoopConfig(), seed=1).run(600.0)
    m = M.compute_regulatory_metrics(r["reports"], 600.0)
    assert m["report_interval_compliance"] < 1.0


def test_loop_seed_reproducible(link):
    a = ClosedLoop(link, cfg=LoopConfig(), seed=5).run(200.0)
    b = ClosedLoop(link, cfg=LoopConfig(), seed=5).run(200.0)
    assert a["n_commands_confirmed"] == b["n_commands_confirmed"]
    assert len(a["reports"]) == len(b["reports"])
