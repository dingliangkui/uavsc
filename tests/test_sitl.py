"""W3.1 SITL-lite 测试：协议编解码、机载执行、稳定性与回放。"""

from __future__ import annotations

import math

import pytest

from uavsc.shared.codec import MAVLinkCodec
from uavsc.shared.messages import (SemanticMessage, make_health, make_report,
                                   make_waypoint)
from uavsc.sitl.autopilot import AutopilotConfig, SimpleMultirotorAutopilot
from uavsc.sitl.bridge import SITLBridge, square_mission


@pytest.fixture(scope="module")
def codec():
    return MAVLinkCodec()


def test_codec_frame_lengths_reasonable(codec):
    """三类语义消息都能编成合理长度的 MAVLink 帧。"""
    assert codec.frame_length(make_waypoint(1, 0.0, 38.99, 116.0, 120.0)) >= 40
    assert codec.frame_length(make_report(1, 0.0, 38.99, 116.0, 120.0)) >= 28
    assert codec.frame_length(make_health(1, 0.0)) >= 30


def test_codec_roundtrip_type(codec):
    """编码后能解析回同名 MAVLink 类型。"""
    for m, tname in ((make_waypoint(1, 0, 38.99, 116.0, 120.0),
                      "MAVLink_command_long_message"),
                     (make_report(1, 0, 38.99, 116.0, 120.0),
                      "MAVLink_global_position_int_message"),
                     (make_health(1, 0),
                      "MAVLink_sys_status_message")):
        parsed = codec.parse(codec.encode(m))
        assert parsed and parsed[0]["type"] == tname


def test_autopilot_reaches_waypoint():
    """机载模型能收敛到目标航点。"""
    ap = SimpleMultirotorAutopilot()
    ap.apply([make_waypoint(1, 0.0, 38.991, 116.001, 120.0)])
    ap.apply([SemanticMessage("c", "MODE", 0.0, 0, 20,
                              {"mode": "AUTO", "arm": 1})])
    for _ in range(2000):
        ap.step(0.05)
    assert ap.distance_to(38.991, 116.001) < 5.0


def test_autopilot_battery_drains_when_armed():
    ap = SimpleMultirotorAutopilot()
    ap.apply([SemanticMessage("c", "MODE", 0.0, 0, 20, {"arm": 1})])
    for _ in range(200):
        ap.step(0.1)
    assert ap.state["battery_pct"] < 100.0


def test_bridge_stability_30min():
    """W3.1 验收：闭环稳定运行 ≥30 min 无发散，遥测可回放。"""
    br = SITLBridge()
    r = br.run_stability(duration_s=1800.0, dt=0.1, comm_period_s=30.0)
    assert r["diverged"] is False
    assert r["duration_s"] >= 1800.0
    assert math.isfinite(r["max_speed_mps"])
    assert r["min_battery_pct"] > 0.0
    assert r["telemetry_frames"] > 0
    assert r["replay_ok"] is True


def test_bridge_square_mission_shape():
    m = square_mission(38.99, 116.0, 120.0, side_m=200.0)
    assert len(m) == 5
    assert m[0] == m[-1]        # 闭环回到起点
