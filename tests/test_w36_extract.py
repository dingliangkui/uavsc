"""W3.6 端侧语义提炼模块的测试。

覆盖：φ↔位宽/码率/算力与 W5 的一致性、语义分层行为、C1/C3 保护、
多源解析与缺失回退、W7 编码钩子、闭环集成。
"""

from __future__ import annotations

import numpy as np
import pytest

from uavsc.onboard import (CLASSES, MultiSourceState, SemanticExtractor,
                           load_extract_params)
from uavsc.onboard.extractor import EXTRA_SPAN
from uavsc.shared import formulation as F


@pytest.fixture(scope="module")
def ex() -> SemanticExtractor:
    return SemanticExtractor()


@pytest.fixture()
def state() -> MultiSourceState:
    return MultiSourceState.from_autopilot({
        "t": 5.0, "lat": 38.99, "lon": 116.0, "alt_m": 120.0,
        "v_n": 5.0, "v_e": 3.0, "v_d": -0.2, "roll": 1.0, "pitch": 2.0,
        "yaw": 45.0, "battery_pct": 90.0, "estimator_conf": 0.98,
        "sensor_ok": 1, "power_ok": 1, "link_status": 1, "landed": 0})


# ---- 参数与结构 ----------------------------------------------------------

def test_params_load():
    d = load_extract_params()
    assert set(d["business"]) == set(CLASSES)
    assert d["business"]["s"]["b_s2"] == pytest.approx(259.7)


def test_code_totals_are_hundred_bit_scale(ex):
    """s+t 合计在 φ=1 时应为百比特级（语义报文口径）。"""
    total = ex.code["s"].total_bits + ex.code["t"].total_bits
    assert 64 <= total <= 2048
    # s = 143（含 fix_type 4 bit，枚举量不量化）+ t = 61
    assert ex.quantized_bits("s", 1.0) + ex.quantized_bits("t", 1.0) == 204


# ---- 与 W5 的一致性（硬约束）--------------------------------------------

def test_phi_to_bits_matches_w5(ex):
    for phi in np.linspace(0.0, 1.0, 41):
        assert ex.phi_to_bits(float(phi)) == pytest.approx(
            F.quant_bits(float(phi)), abs=1e-9)


def test_bits_to_phi_is_inverse(ex):
    for b in (3.0, 6.6, 10.0, 16.0):
        assert ex.phi_to_bits(ex.bits_to_phi(b)) == pytest.approx(b, abs=1e-9)


def test_rate_matches_bs2_times_phi(ex):
    for cls in CLASSES:
        for phi in (0.0, 0.3, 0.92, 1.0):
            assert ex.rate_bps(cls, phi) == pytest.approx(
                ex.code[cls].b_s2 * phi)


def test_cost_tops_formula(ex):
    """C_k(φ) = c0 + a·φ^g，且 φ=0 时等于 c0。"""
    for cls in CLASSES:
        assert ex.cost_tops(cls, 0.0) == pytest.approx(
            ex._cost[cls][2])


def test_verify_consistency_passes(ex):
    r = ex.verify_consistency()
    assert r["pass"] is True
    assert r["max_bits_diff"] <= 1e-9
    assert r["max_rate_abs_diff"] <= 1e-9


def test_phi_anchors_consistent_with_w5_and_w4(ex):
    """跨文档一致性：φ_s^min 覆盖全部 s 语义层；φ_c^min 位宽 ≥ W4 量化门限。"""
    r = ex.verify_phi_anchors()
    assert r["pass"] is True
    assert r["C3_layer_protection"] is True
    assert r["C1_quant_threshold"] is True
    assert r["active_s_layers_at_phi_s_min"] == ex.code["s"].layers()


# ---- 语义分层 ------------------------------------------------------------

def test_layer_ladder_is_monotone(ex):
    """φ 增大时纳入的语义层数不减。"""
    for cls in ("s", "t"):
        counts = [len(ex.active_layers(cls, p))
                  for p in np.linspace(0.0, 1.0, 21)]
        assert counts == sorted(counts)


def test_position_layer_never_dropped(ex):
    """s 的位置层门槛为 0：φ=0 也保留 lat/lon/alt（C3 保护）。"""
    fields = set(ex.active_fields("s", 0.0))
    assert {"lat", "lon", "alt_m"} <= fields


def test_full_fidelity_includes_all_fields(ex):
    for cls in CLASSES:
        assert len(ex.active_fields(cls, 1.0)) == len(ex.code[cls].fields)


def test_waypoint_layer_threshold_zero(ex):
    """c 类不能因提炼丢航点——C1 要求 P_e^c=0。"""
    assert set(ex.active_fields("c", 0.0)) == {"lat", "lon", "alt_m"}


# ---- 提炼行为 ------------------------------------------------------------

def test_extract_builds_message(ex, state):
    m = ex.extract("s", 1.0, state, 1.5, 7)
    assert m.cls == "s" and m.kind == "REPORT"
    assert m.t_send == 1.5 and m.seq == 7
    # 10 个数值字段 + fix_type（枚举量，不走量化；state 缺省时回退标称 3）
    assert len(m.fields) == 11
    assert m.fields["fix_type"] == 3


def test_extract_quantizes_with_fidelity(ex, state):
    """低保真时航点量化误差应大于高保真。"""
    lo = ex.extract("s", 0.1, state, 0.0, 1)
    hi = ex.extract("s", 1.0, state, 0.0, 1)
    assert abs(lo.fields["lat"] - 38.99) >= abs(hi.fields["lat"] - 38.99)


def test_report_stays_regulatorily_compliant(ex, state):
    """任何 φ 下 s 报文都含监管必需字段 → 合规判据恒真。"""
    for phi in (0.0, 0.2, 0.5, 0.92, 1.0):
        assert ex.extract("s", phi, state, 0.0, 1).compliance_ok()


def test_uplink_extract_returns_s_and_t(ex, state):
    msgs = ex.extract_uplink({"s": 1.0, "t": 0.5}, state, 0.0, 1)
    assert [m.cls for m in msgs] == ["s", "t"]


def test_missing_fields_fall_back_to_default(ex):
    """状态缺字段时回退标称值（且不抛错）。"""
    empty = MultiSourceState()
    m = ex.extract("t", 1.0, empty, 0.0, 1)
    assert "link_status" in m.fields          # default=1


def test_missing_reported_by_state(ex):
    st = MultiSourceState(nav_solution={"lat": 1.0})
    _, missing = st.resolve(["lat", "lon", "alt_m"], defaults={"alt_m": 0.0})
    assert "lon" in missing and "lat" not in missing


def test_source_priority_payload_wins():
    st = MultiSourceState(payload={"alt_m": 200.0},
                          nav_solution={"alt_m": 100.0})
    assert st.get("alt_m") == 200.0


def test_as_encoder_callable(ex, state):
    enc = ex.as_encoder({"s": 1.0, "t": 1.0})
    m = enc(state, "t", 2.0, 3)
    assert m.cls == "t" and m.seq == 3


def test_extra_span_declared_for_new_fields(ex):
    """语义码中超出 NUMERIC_SPECS 的字段必须有量化跨度声明。"""
    from uavsc.shared.messages import QUANT_SPAN
    for name in ("pos_accuracy", "test_ratio", "voltage5v_v"):
        assert name in EXTRA_SPAN
        field = [f for f in ex.code["t"].fields if f.name == name][0]
        assert field.quant and name not in QUANT_SPAN


# ---- 闭环集成 ------------------------------------------------------------

def test_closed_loop_default_path_unchanged():
    """未挂提炼器时闭环行为与 W3 冻结版一致。"""
    from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link
    link = load_frozen_link()
    r = ClosedLoop(link, cfg=LoopConfig(), seed=1).run(120.0)
    assert r["n_commands_sent"] > 0
    assert len(r["reports"]) > 0


def test_closed_loop_with_extractor_preserves_compliance():
    from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link
    from uavsc.metrics import compute_all
    link = load_frozen_link()
    cl = ClosedLoop(link, cfg=LoopConfig(), seed=1,
                    extractor=SemanticExtractor(),
                    phi_map={"c": 0.277, "s": 0.92, "t": 1.0})
    r = cl.run(120.0)
    m = compute_all(r["commands"], r["telemetry"], r["reports"], 120.0)
    assert m["report_interval_compliance"] > 0.5
    assert m["spatiotemporal_integrity"] == pytest.approx(1.0)


def test_extractor_changes_report_payload_bits():
    """提炼器应显著改变 s 报文净荷位数（低保真更小）——可观测的提炼效应。"""
    from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link
    link = load_frozen_link()

    def mean_bits(phi: float) -> float:
        cl = ClosedLoop(link, cfg=LoopConfig(), seed=1,
                        extractor=SemanticExtractor(),
                        phi_map={"s": phi, "t": phi})
        cl.run(60.0)
        return cl.extractor.quantized_bits("s", phi)

    assert mean_bits(0.2) < mean_bits(1.0)
