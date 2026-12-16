"""W3.3 比特级失真测试：丢帧 / 量化 / 时延。"""

from __future__ import annotations

import numpy as np
import pytest

from uavsc.distortion.bit_level import (LATENCY_MS_RANGE, LOSS_RANGE,
                                        QUANT_BITS_RANGE, BitDistortionConfig,
                                        BitLevelDistorter, expected_retx,
                                        field_bits, quantize_message,
                                        quantize_value, transport_latency_ms)
from uavsc.shared.messages import QUANT_SPAN, make_waypoint


def test_field_bits_ratio_high6_low3():
    """排期口径：监管关键量"高 6 位"、派生量"低 3 位"。"""
    assert field_bits("lat", 6) == 6
    assert field_bits("v_n", 6) == 3
    assert field_bits("lat", 10) == 10
    assert field_bits("v_n", 10) == 7


def test_quantize_uses_local_span():
    """量化按局域跨度，步长 = span / 2^bits。"""
    step = QUANT_SPAN["lat"] / 2 ** 6
    q = quantize_value(38.99, QUANT_SPAN["lat"], 6)
    assert abs(q - 38.99) <= step
    # 位宽越高误差越小
    e6 = abs(quantize_value(38.991234, QUANT_SPAN["lat"], 6) - 38.991234)
    e16 = abs(quantize_value(38.991234, QUANT_SPAN["lat"], 16) - 38.991234)
    assert e16 < e6


def test_loss_scan_within_acceptance_range():
    """丢包率扫描覆盖 0–30%。"""
    d = BitLevelDistorter()
    rows = d.scan_loss()
    assert rows[0]["loss_prob"] == pytest.approx(LOSS_RANGE[0])
    assert rows[-1]["loss_prob"] == pytest.approx(LOSS_RANGE[1])
    assert all(0.0 <= r["delivered_frac"] <= 1.0 for r in rows)


def test_quant_scan_covers_3_to_16():
    rows = BitLevelDistorter().scan_quantization()
    assert rows[0]["quant_bits"] == QUANT_BITS_RANGE[0]
    assert rows[-1]["quant_bits"] == QUANT_BITS_RANGE[1]
    # 单调：位宽升高误差不升
    errs = [r["waypoint_error_m"] for r in rows]
    assert errs[0] > errs[-1]


def test_latency_harq_analytic():
    """时延 = 调度周期 + 期望重传 × RTT（丢包增大时延）。"""
    base = transport_latency_ms(BitDistortionConfig(loss_prob=0.0))
    assert base == pytest.approx(100.0)
    hi = transport_latency_ms(BitDistortionConfig(loss_prob=0.3,
                                                  max_retx=3))
    assert hi > base
    assert expected_retx(0.0, 3) == 0.0
    assert expected_retx(0.5, 1) == pytest.approx(0.5)
    explicit = transport_latency_ms(BitDistortionConfig(latency_ms=1500.0))
    assert explicit == pytest.approx(1500.0)
    assert LATENCY_MS_RANGE == (100.0, 2000.0)


def test_loss_is_reproducible_with_seed():
    msgs = [make_waypoint(i, 0.0, 38.99, 116.0, 120.0) for i in range(200)]
    a = [BitLevelDistorter(BitDistortionConfig(loss_prob=0.3), seed=7)
         .transmit(m)[0] for m in msgs]
    b = [BitLevelDistorter(BitDistortionConfig(loss_prob=0.3), seed=7)
         .transmit(m)[0] for m in msgs]
    assert a == b


def test_quantize_message_preserves_kind():
    m = make_waypoint(1, 0.0, 38.991234, 116.005678, 123.4)
    q = quantize_message(m, 8)
    assert q.kind == m.kind and q.cls == m.cls
    assert q.fields["lat"] != m.fields["lat"]      # 确实被量化
