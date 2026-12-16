"""W4.2 失真映射函数测试。"""

from __future__ import annotations

import pytest

from uavsc.shared import distortion_map as DM


def test_quant_error_ramp_boundaries():
    c = DM.DEFAULT_COEFFICIENTS
    assert DM.quant_error_prob(c.quant_b_lo, c) == pytest.approx(1.0)
    assert DM.quant_error_prob(c.quant_b_hi, c) == pytest.approx(0.0)
    # 未启用（0）→ 无误差
    assert DM.quant_error_prob(0, c) == 0.0


def test_loss_below_tolerable_is_recoverable():
    """丢包低于可容忍值不改指令（对应 W3 实测：30% 丢包仍 100% 成功）。"""
    assert DM.command_error(loss_prob=0.30) == 0.0
    assert DM.command_success(loss_prob=0.30) == pytest.approx(1.0)


def test_offset_error_grows_with_offset():
    e50 = DM.command_error(offset_m=200.0)
    e0 = DM.command_error(offset_m=0.0)
    assert e0 == 0.0 and e50 == pytest.approx(1.0)


def test_recovery_latency_formula():
    assert DM.recovery_latency_ms(latency_ms=1500.0) == pytest.approx(1500.0)
    base = DM.recovery_latency_ms(loss_prob=0.0)
    assert base == pytest.approx(100.0)
    hi = DM.recovery_latency_ms(loss_prob=0.3)
    assert hi > base


def test_regulatory_loss_is_complement():
    for v in (0.0, 0.1, 0.2, 0.3):
        assert DM.regulatory_loss(v) == pytest.approx(
            1.0 - DM.regulatory_compliance(v))


def test_task_degradation_ranges():
    assert DM.task_degradation(offset_m=0.0, rho=1.0) == pytest.approx(0.0)
    assert DM.task_degradation(offset_m=300.0, rho=1.0) == pytest.approx(1.0)
    assert DM.task_degradation(offset_m=0.0, rho=0.0) == pytest.approx(1.0)


def test_fit_coefficients_recovers_known_ramp():
    # 造一份与真实模型一致的数据
    rows = []
    for v in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        rows.append({"distortion": "loss", "value": v,
                     "command_success_rate_mean": 1.0,
                     "report_interval_compliance_mean": 0.93 - 0.9 * v})
    for b in range(3, 17):
        succ = 1.0 - min(1.0, max(0.0, (6.6 - b) / (6.6 - 5.0)))
        rows.append({"distortion": "quant", "value": b,
                     "command_success_rate_mean": succ,
                     "report_interval_compliance_mean": 0.93})
    for x in [100.0, 500.0, 1000.0, 2000.0]:
        rows.append({"distortion": "latency", "value": x,
                     "command_success_rate_mean": 1.0,
                     "report_interval_compliance_mean": 0.93,
                     "closed_loop_period_ms_mean": 13000 + 1.0 * x})
    c = DM.fit_coefficients(rows)
    assert c.compliance_base == pytest.approx(0.93, abs=0.02)
    assert c.compliance_loss_slope == pytest.approx(0.9, abs=0.05)
    assert c.loop_period_lat_slope == pytest.approx(1.0, abs=0.02)
    assert 4.5 <= c.quant_b_lo <= 5.5 and 6.0 <= c.quant_b_hi <= 7.0


def test_validate_passes_on_self_consistent_data():
    c = DM.DEFAULT_COEFFICIENTS
    rows = []
    for v in [0.0, 0.1, 0.2, 0.3]:
        rows.append({"distortion": "loss", "value": v,
                     "command_success_rate_mean": DM.command_success(
                         loss_prob=v, c=c),
                     "report_interval_compliance_mean":
                         DM.regulatory_compliance(v, c)})
    res = DM.validate(rows, c)
    assert res["pass"] is True
    assert res["command_success_rate_max_rel_err"] < 1e-6


def test_save_load_coefficients(tmp_path):
    c = DM.MapCoefficients(quant_b_lo=5.2, quant_b_hi=6.8)
    p = DM.save_coefficients(c, tmp_path / "m.json")
    c2 = DM.load_coefficients(p)
    assert c2.quant_b_lo == pytest.approx(5.2)
    assert c2.quant_b_hi == pytest.approx(6.8)
