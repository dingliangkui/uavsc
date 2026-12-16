"""W4.5 经验查表兜底测试。"""

from __future__ import annotations

import pytest

from uavsc.shared.distortion_map import DEFAULT_COEFFICIENTS
from uavsc.ground.empirical_map import EmpiricalMap, compare


def _write_summary(tmp_path):
    import csv
    p = tmp_path / "summary.csv"
    rows = []
    for v in (0.0, 0.1, 0.2, 0.3):
        rows.append({"distortion": "loss", "value": v,
                     "command_success_rate_mean": 1.0,
                     "report_interval_compliance_mean": 0.93 - 0.9 * v,
                     "closed_loop_period_ms_mean": 13400.0,
                     "waypoint_error_m_mean": 0.8,
                     "spatiotemporal_integrity_mean": 1.0})
    for b in (6, 8, 10):
        rows.append({"distortion": "quant", "value": b,
                     "command_success_rate_mean": 0.6 if b == 6 else 1.0,
                     "report_interval_compliance_mean": 0.93,
                     "closed_loop_period_ms_mean": 13400.0,
                     "waypoint_error_m_mean": 30.0 if b == 6 else 3.0,
                     "spatiotemporal_integrity_mean": 1.0})
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return p


def test_build_and_interpolate(tmp_path):
    emp = EmpiricalMap.from_summary_csv(_write_summary(tmp_path))
    # 中间点线性插值
    got = emp.predict("loss", 0.15)["report_interval_compliance"]
    assert 0.93 - 0.9 * 0.2 < got < 0.93 - 0.9 * 0.1
    cov = emp.coverage()
    assert cov["loss"] == [0.0, 0.3]


def test_predict_endpoint_clamps(tmp_path):
    emp = EmpiricalMap.from_summary_csv(_write_summary(tmp_path))
    got = emp.predict("loss", 0.5)["report_interval_compliance"]   # 超范围→端点
    assert got == pytest.approx(0.93 - 0.9 * 0.3)


def test_compare_returns_deviation(tmp_path):
    emp = EmpiricalMap.from_summary_csv(_write_summary(tmp_path))
    comp = compare(emp, DEFAULT_COEFFICIENTS)
    assert "loss" in comp
    assert comp["loss"]["max_abs_dev"] >= 0.0
    assert "applicable_range" in comp


def test_to_csv_roundtrip(tmp_path):
    emp = EmpiricalMap.from_summary_csv(_write_summary(tmp_path))
    out = emp.to_csv(tmp_path / "emp.csv")
    assert out.exists()
    emp2 = EmpiricalMap.from_summary_csv(out)      # 交付表可直接再读
    assert emp2.coverage() == emp.coverage()
