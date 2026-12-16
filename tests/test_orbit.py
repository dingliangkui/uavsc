"""W2.1 轨道与可见性模型测试。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from uavsc.traj.orbit import (LIT17_DWELL_S, CircularOrbit, GroundNode,
                              OrbitConfig, sample_times)

PARAMS = Path(__file__).resolve().parents[1] / "params" / "constellation.yaml"


@pytest.fixture(scope="module")
def orbit() -> CircularOrbit:
    return CircularOrbit(OrbitConfig.from_yaml(PARAMS),
                         GroundNode.from_yaml(PARAMS))


def test_period_is_typical_leo(orbit):
    """600 km 圆轨道周期应在 90–100 min（典型 LEO）。"""
    minutes = orbit.period_s / 60.0
    assert 90.0 < minutes < 100.0, f"周期 {minutes:.1f} min 偏离典型 LEO"
    assert minutes == pytest.approx(96.5, abs=1.0)


def test_orbital_and_ground_speed_ordering(orbit):
    """地面轨迹速度必须小于轨道速度（地球自转的扣除）。"""
    v_orb = orbit.orbital_speed_m_s
    v_gnd = orbit.ground_track_speed_m_s
    assert v_orb == pytest.approx(7561.0, rel=0.01)
    assert v_gnd < v_orb
    assert v_gnd == pytest.approx(6631.0, rel=0.01)


def test_dwell_time_matches_lit17_scale(orbit):
    """驻留时间须与文献 [17] 同量级，偏差比应可解释（本模型≈1.14）。"""
    for r in orbit.dwell_comparison():
        assert r["ratio"] == pytest.approx(1.142, abs=0.02), \
            f"{r['beam_km']:.0f} km 波束偏差比 {r['ratio']} 超出预期"
        # 量级一致：偏差不超过 30%
        assert 0.7 < r["ratio"] < 1.3


def test_lit17_implies_orbital_speed(orbit):
    """偏差溯源：文献 [17] 隐含速度应接近轨道速度（而非地面轨迹速度）。

    这是偏差归因的定量依据——[17] 未做地表投影与自转扣除。
    """
    for beam, lit_s in LIT17_DWELL_S.items():
        implied = beam * 1e3 / lit_s
        assert abs(implied - orbit.orbital_speed_m_s) / orbit.orbital_speed_m_s \
            < 0.01, "文献隐含速度应接近轨道速度"
        # 与本模型地面轨迹速度差异明显
        assert abs(implied - orbit.ground_track_speed_m_s) > 500.0


def test_elevation_within_physical_range(orbit):
    """仰角必须在 [-90, 90] 度内。"""
    t = sample_times(orbit.period_s, 5.0)
    el = orbit.elevation_deg(t)
    assert np.all(el >= -90.0 - 1e-9) and np.all(el <= 90.0 + 1e-9)
    assert el.max() > 0.0, "存在仰角为正的弧段"


def test_visible_windows_respect_threshold(orbit):
    """窗口内的仰角必须 ≥ 门限，且窗口时长在合理量级。"""
    el_min = 10.0
    t = sample_times(orbit.period_s, 1.0)
    wins = orbit.service_windows(t, el_min)
    assert wins, "至少应有一个可见窗口"
    el = orbit.elevation_deg(t)
    for a, b in wins:
        seg = el[(t >= a) & (t <= b)]
        assert seg.size > 0
        assert seg.min() >= el_min - 0.2, "窗口内出现低于门限的采样"
        assert 60.0 < (b - a) < 900.0, f"窗口时长 {b-a:.0f}s 异常"


def test_slant_range_decreases_toward_zenith(orbit):
    """仰角越高，斜距越短（几何自洽）。"""
    el_grid = np.array([10.0, 20.0, 40.0, 60.0, 90.0])
    R = orbit.cfg.earth_radius_km
    h = orbit.cfg.altitude_km
    el_r = np.radians(el_grid)
    d = np.sqrt((R + h) ** 2 - (R * np.cos(el_r)) ** 2) - R * np.sin(el_r)
    assert np.all(np.diff(d) < 0), "斜距应随仰角单调下降"
    assert d[-1] == pytest.approx(h, rel=0.01), "过顶斜距应等于轨道高度"


def test_doppler_sign_and_magnitude(orbit):
    """多普勒应在接近/远离时反号，量级在数十 kHz（S 波段）。"""
    t = sample_times(orbit.period_s, 1.0)
    fd = orbit.doppler_hz(t, 2.0)
    assert fd.min() < 0 < fd.max()
    assert 10e3 < np.abs(fd).max() < 100e3


def test_summary_consistency(orbit):
    """汇总字段自洽。"""
    s = orbit.summary()
    assert s["semi_major_km"] == pytest.approx(
        orbit.cfg.earth_radius_km + orbit.cfg.altitude_km)
    assert s["period_s"] == pytest.approx(orbit.period_s)
    assert math.isfinite(s["ground_track_speed_m_s"])
