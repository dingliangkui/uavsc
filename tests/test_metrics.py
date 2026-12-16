"""W3.5 指标采集框架测试。"""

from __future__ import annotations

import pytest

from uavsc import metrics as M


def test_metric_specs_cover_control_and_regulatory():
    sides = {v[0] for v in M.METRIC_SPECS.values()}
    assert "control" in sides and "regulatory" in sides
    assert "command_success_rate" in M.METRIC_SPECS
    assert "report_interval_compliance" in M.METRIC_SPECS


def test_compute_control_metrics_synthetic():
    cmds = [{"t_sent": 0.0, "t_confirm": 1.0,
             "sent": [38.99, 116.0], "exec": [38.99, 116.0]}]
    tele = [{"t_sent": 0.0, "t_recv": 0.1}]
    r = M.compute_control_metrics(cmds, tele, 10.0)
    assert r["command_success_rate"] == pytest.approx(1.0)
    assert r["closed_loop_period_ms_mean"] == pytest.approx(1000.0)
    assert r["telem_aoi_ms_mean"] == pytest.approx(100.0)


def test_compute_regulatory_interval_compliance():
    # 收报时刻 1,2,3,5 → 间隔 1,1,2 → 3 段中 2 段达标
    reps = [{"t_recv": t, "compliance_ok": True, "fields_present": 10,
             "fields_required": 10} for t in (1.0, 2.0, 3.0, 5.0)]
    r = M.compute_regulatory_metrics(reps, 10.0)
    assert r["report_interval_compliance"] == pytest.approx(2.0 / 3.0)
    assert r["field_completeness"] == pytest.approx(1.0)
    assert r["spatiotemporal_integrity"] == pytest.approx(1.0)


def test_field_completeness_partial():
    reps = [{"t_recv": 1.0, "compliance_ok": False, "fields_present": 7,
             "fields_required": 10}]
    r = M.compute_regulatory_metrics(reps, 10.0)
    assert r["field_completeness"] == pytest.approx(0.7)
    assert r["spatiotemporal_integrity"] == pytest.approx(0.0)


def test_recorder_json_roundtrip(tmp_path):
    rec = M.MetricsRecorder(M.ExperimentMeta(scenario="s1", config="c1",
                                             seed=42))
    rec.set_metrics({"command_success_rate": 0.9})
    p = rec.to_json(tmp_path / "a.json")
    recs = M.load_records(p)
    assert recs[0]["scenario"] == "s1"
    assert recs[0]["seed"] == 42
    assert recs[0]["schema_version"] == M.SCHEMA_VERSION
    assert recs[0]["metrics"]["command_success_rate"] == pytest.approx(0.9)


def test_filter_records_by_key():
    recs = [{"scenario": "a", "config": "c", "seed": 1},
            {"scenario": "b", "config": "c", "seed": 1},
            {"scenario": "a", "config": "c", "seed": 2}]
    assert len(M.filter_records(recs, scenario="a")) == 2
    assert len(M.filter_records(recs, scenario="a", seed=1)) == 1
    assert len(M.filter_records(recs)) == 3
