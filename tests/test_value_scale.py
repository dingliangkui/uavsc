"""W4.3 统一价值尺度测试。"""

from __future__ import annotations

import pytest

from uavsc.onboard.value_runtime import (BusinessValueScale,
                                         WeightConfig,
                                         default_value_scale)


def test_values_in_unit_range():
    vs = default_value_scale()
    for lp in (0.0, 0.15, 0.3):
        assert 0.0 <= vs.v_c(loss_prob=lp) <= 1.0
        assert 0.0 <= vs.v_s(loss_prob=lp) <= 1.0
    for off in (0.0, 200.0, 500.0):
        assert 0.0 <= vs.v_t(offset_m=off) <= 1.0


def test_weights_normalize():
    w = WeightConfig(2.0, 2.0, 1.0).normalized()
    assert w.w_c + w.w_s + w.w_t == pytest.approx(1.0)
    assert w.w_c == pytest.approx(0.4)


def test_total_is_weighted_sum():
    vs = default_value_scale()
    b = vs.breakdown(loss_prob=0.1)
    w = b["weights"]
    expect = w["c"] * b["v_c"] + w["s"] * b["v_s"] + w["t"] * b["v_t"]
    assert b["total"] == pytest.approx(expect)


def test_dimensional_check_passes():
    d = default_value_scale().dimensional_check()
    assert d["all_values_in_range"] is True
    assert d["weights_normalized"] is True
    assert "dimensionless" in d["unit"]


def test_weight_sensitivity_reported():
    s = default_value_scale().weight_sensitivity()
    assert s["max_abs_dev"] >= 0.0
    assert "robust" in s and isinstance(s["robust"], bool)


def test_value_decreases_with_distortion():
    vs = BusinessValueScale()
    assert vs.total(loss_prob=0.0) > vs.total(loss_prob=0.3)
    assert vs.total(offset_m=0.0) > vs.total(offset_m=300.0)
