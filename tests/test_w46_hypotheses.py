"""W4.6 可压缩性假设检验的测试。

覆盖：H2 检验构造修正（共同覆盖 / 飞行阶段 / 上位语义类别 / 双定义口径）、
Jaccard 诊断、条件外延归因，以及在全量日志上的集成验证（无日志时 skip）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from uavsc.hypotheses import (H2_OVERLAP_THRESHOLD, FieldStat, check_h2,
                              derive_s_star, field_key,
                              restrict_to_common_coverage, semantic_category,
                              stability_jaccard)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ULGS = sorted(RAW.glob("*.ulg")) + sorted((RAW / "public").glob("*.ulg"))


def _load_w46():
    spec = importlib.util.spec_from_file_location(
        "w46", ROOT / "scripts" / "w46_hypotheses.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- 语义类别 ------------------------------------------------------------

def test_semantic_category_basic():
    assert semantic_category("vehicle_gps_position") == "position"
    assert semantic_category("vehicle_attitude") == "attitude"
    assert semantic_category("battery_status") == "power"
    assert semantic_category("telemetry_status") == "link"


def test_gps_velocity_maps_to_kinematics():
    assert semantic_category("vehicle_gps_position", "vel_n_m_s") == "kinematics"
    assert semantic_category("vehicle_gps_position", "lat") == "position"


def test_unknown_topic_is_other():
    assert semantic_category("some_new_topic") == "other"


# ---- FieldStat / derive_s_star ------------------------------------------

def test_field_stat_degenerate_uses_informative():
    a = FieldStat("t", "f", 100, 1, 0.0, 8, informative=False)
    b = FieldStat("t", "f", 100, 5, 2.0, 8, informative=True)
    assert a.degenerate and not b.degenerate


def test_field_stat_degenerate_fallback_min_unique():
    assert FieldStat("t", "f", 10, 2, 1.0, 8).degenerate
    assert not FieldStat("t", "f", 10, 3, 1.0, 8).degenerate


def test_derive_s_star_field_vs_category():
    stats = [
        FieldStat("vehicle_gps_position", "lat", 10, 5, 2.0, 32,
                  informative=True),
        FieldStat("vehicle_gps_position", "lon", 10, 5, 2.0, 32,
                  informative=True),
        FieldStat("battery_status", "remaining", 10, 1, 0.0, 8,
                  informative=False),
    ]
    field_s = derive_s_star(stats)
    assert field_s == {"vehicle_gps_position:lat", "vehicle_gps_position:lon"}
    cat_s = derive_s_star(stats, granularity="category")
    assert cat_s == {"position"}


def test_derive_s_star_respects_universe():
    stats = [FieldStat("a", "x", 10, 5, 1.0, 8, informative=True)]
    assert derive_s_star(stats, universe={"b:y"}) == set()


# ---- stability_jaccard / restrict ---------------------------------------

def test_stability_jaccard_identical():
    d = stability_jaccard({"s1": {"a", "b"}, "s2": {"a", "b"}})
    assert d["min"] == pytest.approx(1.0)
    assert d["n_pairs"] == 1


def test_stability_jaccard_worst_pair():
    d = stability_jaccard({"s1": {"a", "b"}, "s2": {"a", "b", "c"},
                           "s3": {"x"}})
    assert d["min"] == pytest.approx(0.0)
    assert d["worst"]["a"] in {"s1", "s2"}


def test_stability_jaccard_handles_two_empty():
    d = stability_jaccard({"s1": set(), "s2": set()})
    assert d["min"] == pytest.approx(1.0)


def test_restrict_to_common_coverage():
    s = {"s1": {"a", "b", "c"}, "s2": {"b", "c", "d"}}
    cov = {"s1": {"a", "b", "c"}, "s2": {"b", "c", "d"}}
    out, common = restrict_to_common_coverage(s, cov)
    assert common == {"b", "c"}
    assert out == {"s1": {"b", "c"}, "s2": {"b", "c"}}


# ---- check_h2 修正构造 ---------------------------------------------------

def test_check_h2_universe_restores_equality():
    """共同覆盖口径：覆盖率差异被排除后 Jaccard 应回到 1.0。"""
    a = {"a", "b", "extra_a"}
    b = {"a", "b", "extra_b"}
    base = check_h2({"s1": a, "s2": b})
    assert base.statistic < 1.0
    fixed = check_h2({"s1": a, "s2": b}, universe={"a", "b"})
    assert fixed.statistic == pytest.approx(1.0)
    assert fixed.holds


def test_check_h2_exposes_pair_diagnostics():
    r = check_h2({"s1": {"a", "b"}, "s2": {"a", "b", "c"},
                  "s3": {"a", "b"}})
    assert len(r.pairs) == 3
    assert all({"a", "b", "jaccard", "n_inter"} <= set(p) for p in r.pairs)


def test_check_h2_label_appears_in_detail():
    r = check_h2({"s1": {"a"}, "s2": {"a"}}, label="飞行阶段")
    assert "飞行阶段" in r.detail


# ---- 脚本辅助函数 --------------------------------------------------------

def test_s_star_required_is_phi_and_coverage():
    w46 = _load_w46()
    keys = {"t1:f1", "t1:f2", "t2:f3"}
    req = {"t1:f1", "t2:f3", "t3:f4"}
    assert w46.s_star_required(keys, req) == {"t1:f1", "t2:f3"}


def test_s_star_empirical_drops_degenerate():
    w46 = _load_w46()
    stats = {
        "t1:f1": FieldStat("t1", "f1", 10, 5, 2.0, 8, informative=True),
        "t1:f2": FieldStat("t1", "f2", 10, 1, 0.0, 8, informative=False),
    }
    bs = w46.s_star_empirical(stats, {"t1:f1", "t1:f2"})
    assert bs == {"t1:f1"}


def test_conditional_fields_identifies_extension():
    w46 = _load_w46()
    sets = {"A": {"x", "y", "z"}, "B": {"x", "y"}, "C": {"x", "y"}}
    rows = w46.conditional_fields(sets)
    assert len(rows) == 1
    assert rows[0]["字段"] == "z"
    assert "A" in rows[0]["纳入场景"]


def test_phase_timeline_maps_codes():
    w46 = _load_w46()
    assert w46.PHASES[0] == "地面" and w46.PHASES[3] == "巡航/悬停"


# ---- 集成（真实日志）-----------------------------------------------------

@pytest.mark.skipif(not ULGS, reason="无真实 ULog 样本")
def test_h1_holds_and_sstar_built_on_real_log():
    w46 = _load_w46()
    req = w46.required_universe()
    req_keys = {field_key(t, f) for t, fs in req.items() for f in fs}
    r = w46.process_log(ULGS[0], req, cap=6000)
    assert r["coverage"]
    # Φ-必要口径：S* ⊆ Φ 必需字段
    sr = w46.s_star_required(r["coverage"], req_keys)
    assert sr <= req_keys
    # 经验口径：S* ⊆ Φ-必要口径
    se = w46.s_star_empirical(r["stats"], req_keys)
    assert se <= sr


@pytest.mark.skipif(len(ULGS) < 2, reason="日志不足 2 份")
def test_h2_common_coverage_is_stable_on_two_real_logs():
    """共同覆盖口径下，Φ-必要 S* 应跨日志完全一致（H2-R 的核心主张）。"""
    w46 = _load_w46()
    req = w46.required_universe()
    req_keys = {field_key(t, f) for t, fs in req.items() for f in fs}
    a = w46.process_log(ULGS[0], req, cap=4000)
    b = w46.process_log(ULGS[1], req, cap=4000)
    common = a["coverage"] & b["coverage"]
    sa = w46.s_star_required(a["coverage"], req_keys) & common
    sb = w46.s_star_required(b["coverage"], req_keys) & common
    assert sa == sb
    assert check_h2({"a": sa, "b": sb}).statistic == pytest.approx(1.0)
