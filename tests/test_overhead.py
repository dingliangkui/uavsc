"""协议开销模型单元测试（W1.5 验收）。

运行： pytest -q
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from uavsc.overhead import (
    BEIDOU_FRAME_BITS_GLOBAL,
    BEIDOU_FRAME_BITS_REGION,
    RATE_TIERS,
    OverheadModel,
    ServiceProfile,
    default_services,
)

PARAMS = Path(__file__).resolve().parents[1] / "params" / "overhead.yaml"


@pytest.fixture(scope="module")
def model() -> OverheadModel:
    return OverheadModel.from_yaml(PARAMS)


@pytest.fixture(scope="module")
def svcs() -> dict[str, ServiceProfile]:
    return default_services()


# ---- 换算正确性 ----------------------------------------------------
def test_wire_bits_matches_hand_calc(model: OverheadModel) -> None:
    # 监管净荷 200 bit：(200 + (12+2)*8) * 1.75 = 546 bit
    assert model.wire_bits(200) == 546


def test_overhead_factor_in_report_range(model: OverheadModel, svcs) -> None:
    """报告表 2 取 k ∈ [2,3]；本模型在 200 bit 净荷处应落在此区间内。"""
    k = model.overhead_factor(svcs["s"].payload_bits)
    assert 2.0 <= k <= 3.0, f"监管报文开销系数 {k:.3f} 超出报告表 2 的 [2,3] 区间"


def test_overhead_factor_grows_as_payload_shrinks(model: OverheadModel) -> None:
    """固定头开销占比随净荷减小而升高——这是保留 k(P) 依赖关系的理由。"""
    small = [model.overhead_factor(p) for p in (400, 200, 100)]
    large = model.overhead_factor(1600)
    assert small == sorted(small), f"k 未随净荷减小而单调上升：{small}"
    assert large < small[0], f"大报文开销 {large:.3f} 未低于小报文 {small[0]:.3f}"


def test_payload_bits_must_be_positive(model: OverheadModel) -> None:
    with pytest.raises(ValueError):
        model.wire_bits(0)


# ---- 档位—保障能力（表 3 的可计算版本）---------------------------
def test_report_finding_400bps_is_infeasible(model: OverheadModel, svcs) -> None:
    """报告表 2 的核心结论：在 400 bps 档，仅监管报送一项即已占满甚至超出容量。"""
    share = model.rate_share(svcs["s"], 400)
    assert share >= 1.0, f"400 bps 档监管占用比为 {share:.3f}，与报告表 2 结论不符"


def test_total_demand_exceeds_lowest_tier(model: OverheadModel, svcs) -> None:
    """三类业务原始需求合计应超出最低档容量（表 2 合计行结论）。"""
    demand = model.total_demand_bps(svcs)
    assert demand > RATE_TIERS[0], f"合计需求 {demand:.0f} bps 未超出 400 bps"


def test_payload_budget_monotone_in_tier(model: OverheadModel, svcs) -> None:
    """档位越高，任务语义可用净荷预算越大。"""
    budgets = [model.payload_budget_bps(svcs["s"], t) for t in RATE_TIERS]
    assert budgets == sorted(budgets), f"预算未随档位单调上升：{budgets}"


def test_payload_budget_is_payload_not_wire(model: OverheadModel, svcs) -> None:
    """返回的预算须是净荷口径：同频下能容纳的报文数应与预算成正比。"""
    tier = 1200
    budget = model.payload_budget_bps(svcs["s"], tier)
    # 该预算用于承载 120 bit 的任务语义报文时，其链路占用不得超过剩余容量
    svc_t = svcs["t"]
    n = math.floor(budget / model.wire_bits(svc_t.payload_bits))
    used = model.wire_bits(svc_t.payload_bits) * n * svc_t.effective_freq_hz
    reserve = tier - model.rate_share(svcs["s"], tier) * tier
    assert used <= reserve + 1e-6


def test_zero_budget_when_hard_service_consumes_all(model: OverheadModel, svcs) -> None:
    """预留带宽吃掉全部余量时，预算为 0（对应表 3 的"无余量"行）。"""
    assert model.payload_budget_bps(svcs["s"], 400, reserved_bps=1000) == 0.0


# ---- 自检与实测校正接口 --------------------------------------------
def test_validate_rejects_incomplete_service_set(model: OverheadModel, svcs) -> None:
    partial = {"c": svcs["c"], "t": svcs["t"]}
    with pytest.raises(ValueError, match="s"):
        model.validate(partial)
    model.validate(svcs)  # 完整集合不应抛错


def test_specsheet_correction_switches_parameters() -> None:
    """样机到位后一键切到实测口径，且校正来源被记录。"""
    base = OverheadModel(header_bytes=12, crc_bytes=2, fec_ratio=2.0)
    updated = base.to_specsheet(header_bytes=8, crc_bytes=4, fec_ratio=1.5)
    assert updated.header_bytes == 8
    assert updated.fec_ratio == 1.5
    assert "fec_ratio" in updated.specsheet_correction
    # 校正后开销应低于原估算
    assert updated.wire_bits(200) < base.wire_bits(200)


def test_fec_ratio_must_be_at_least_one() -> None:
    with pytest.raises(ValueError):
        OverheadModel(fec_ratio=0.8)


# ---- 常量与报告一致性 ----------------------------------------------
def test_rate_tiers_match_report() -> None:
    assert RATE_TIERS == (400, 600, 1200, 2400)


def test_beidou_frame_limits_match_report() -> None:
    assert BEIDOU_FRAME_BITS_REGION == 14000
    assert BEIDOU_FRAME_BITS_GLOBAL == 560


def test_yaml_rate_tiers_match_module_constant() -> None:
    import yaml
    raw = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    assert tuple(raw["rate_tiers"]) == RATE_TIERS
