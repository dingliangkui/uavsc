"""W3.4 语义级失真测试（≥4 类，纪律三不可省略）。"""

from __future__ import annotations

import numpy as np
import pytest

from uavsc.distortion.semantic_level import (SEMANTIC_TYPES,
                                             SemanticDistortionConfig,
                                             SemanticDistorter,
                                             judge_offset)
from uavsc.shared.messages import make_mode, make_report, make_waypoint


def test_four_semantic_types_defined():
    """验收要求 ≥4 类语义失真。"""
    assert len(SEMANTIC_TYPES) >= 4
    assert set(SEMANTIC_TYPES) == {"waypoint_offset", "mode_confusion",
                                   "priority_inversion",
                                   "regulatory_field_loss"}


def test_offset_within_tolerance_recoverable():
    jd = judge_offset(30.0, 50.0)
    assert jd.recoverable is True and jd.intent_preserved is True
    assert 0.0 <= jd.value_loss < 1.0


def test_offset_beyond_tolerance_not_recoverable():
    jd = judge_offset(200.0, 50.0)
    assert jd.recoverable is False and jd.intent_preserved is False
    assert jd.value_loss == pytest.approx(1.0)


def test_waypoint_offset_moves_target():
    d = SemanticDistorter(seed=1)
    msg = make_waypoint(1, 0.0, 38.99, 116.0, 120.0)
    out, jd = d.corrupt_one(msg, "waypoint_offset")
    assert jd.type == "waypoint_offset"
    from uavsc.distortion.bit_level import latlon_error_m
    err = latlon_error_m(msg.fields["lat"], msg.fields["lon"],
                         out.fields["lat"], out.fields["lon"])
    assert err == pytest.approx(200.0, rel=0.01)


def test_mode_confusion_changes_semantics():
    d = SemanticDistorter(seed=2)
    out, jd = d.corrupt_one(make_waypoint(1, 0.0, 38.99, 116.0, 120.0),
                            "mode_confusion")
    assert out.kind == "MODE"          # 航点被误当成模式指令
    assert jd.recoverable is False


def test_priority_inversion_reverses_order():
    d = SemanticDistorter(seed=3)
    msgs = [make_waypoint(i, 0.0, 38.99, 116.0, 120.0) for i in range(3)]
    for i, m in enumerate(msgs):
        m.priority = 10 - i            # 原：第一条最优先
    out, jd = d.corrupt(msgs, "priority_inversion")
    assert [m.priority for m in out] == [0, 1, 2]
    assert out[0] is not None
    assert jd.recoverable is False


def test_regulatory_field_loss_breaks_compliance():
    d = SemanticDistorter(seed=4)
    rep = make_report(1, 0.0, 38.99, 116.0, 120.0)
    assert rep.compliance_ok() is True
    out, jd = d.corrupt_one(rep, "regulatory_field_loss")
    assert out.compliance_ok() is False
    assert jd.recoverable is False


def test_catalogue_has_four_entries():
    cat = SemanticDistorter().catalogue()
    assert len(cat) == 4
    assert all(0.0 <= j.value_loss <= 1.0 for j in cat)
