"""W4.4 通导耦合测试。"""

from __future__ import annotations

import pytest

from uavsc.ground.gnss_coupling import (GnssConfig,
                                        GnssCoupling,
                                        coupling_table,
                                        spatiotemporal_integrity_curve)


def test_position_compliance_flips_at_threshold():
    g = GnssCoupling(GnssConfig(pos_tol_m=5.0, soft_pos_m=0.5))
    assert g.position_compliance(2.0) > 0.95
    assert g.position_compliance(10.0) < 0.05
    assert g.position_compliance(5.0) == pytest.approx(0.5, abs=0.05)


def test_timing_compliance_flips():
    g = GnssCoupling()
    assert g.timing_compliance(20.0) > 0.95
    assert g.timing_compliance(1e7) < 0.05


def test_integrity_is_product():
    g = GnssCoupling()
    a = g.position_compliance(3.0)
    b = g.timing_compliance(1000.0)
    assert g.spatiotemporal_integrity(3.0, 1000.0) == pytest.approx(a * b)


def test_coupling_coefficients_negative():
    """定位误差增大 → 完好性下降（系数为负）。"""
    k = GnssCoupling().coupling_coefficients()
    assert k["k_pos_to_integrity_per_m"] < 0
    assert k["k_timing_to_integrity_per_ns"] < 0
    assert k["pos_threshold_m"] == pytest.approx(5.0)


def test_integrity_curve_crosses_threshold():
    curve = spatiotemporal_integrity_curve([0.0, 2.0, 5.0, 10.0])
    ys = [c["integrity"] for c in curve]
    assert ys[0] > 0.9 and ys[-1] < 0.1
    assert ys[0] > ys[-1]


def test_coupling_table_shape():
    rows = coupling_table()
    assert len(rows) == 5 * 5
    assert all(0.0 <= r["integrity"] <= 1.0 for r in rows)


def test_trec_penalty_scales_with_timing():
    g = GnssCoupling()
    assert g.recovery_latency_ms(1e6) == pytest.approx(1.0)
    assert g.recovery_latency_ms(0.0) == 0.0
