"""W2.2–W2.5 信道层测试：切换中断、速率档位、链路预算、双通道资源。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsc.channel.handover import (LIT25_OUTAGE_MS, LIT25_PERIOD_S,
                                    HandoverConfig, HandoverProcess)
from uavsc.channel.link import (LinkConfig, atmospheric_loss_db, cn0_db_hz,
                                free_space_path_loss_db, link_availability,
                                availability_breakdown)
from uavsc.channel.rate import (RateConfig, chatter_index, compare_hysteresis,
                                count_switches, select_rate, tier_occupancy)
from uavsc.channel.resource import (BeidouConfig, DualChannelModel,
                                    SatelliteConfig, beidou_admission_capacity,
                                    can_replace_main_channel, frame_adequate,
                                    frame_adequacy)

PARAMS = Path(__file__).resolve().parents[1] / "params"
DURATION = 600.0
DT = 0.02


# =========================================================================
# W2.2 切换中断
# =========================================================================
def test_outage_durations_within_lit25_band():
    """中断时长必须落在文献 [25] 的 139–384 ms 区间。"""
    ho = HandoverProcess(HandoverConfig(), seed=1)
    wins = ho.outage_windows(DURATION)
    assert wins, "应产生中断事件"
    durs = np.array([d for _, d in wins])
    lo, hi = LIT25_OUTAGE_MS
    assert durs.min() >= lo - 1e-6
    assert durs.max() <= hi + 1e-6


def test_handover_period_matches_lit25():
    """切换间隔应为 15 s（文献 [25]）。"""
    ho = HandoverProcess(HandoverConfig(), seed=2)
    times = ho.handover_times(DURATION)
    assert times.size >= 2
    gaps = np.diff(times)
    assert np.allclose(gaps, LIT25_PERIOD_S, atol=1e-9)
    assert abs(ho.cfg.period_s - LIT25_PERIOD_S) < 1e-9


def test_handover_is_predictable():
    """星历预测的时刻应与真值完全一致（时长按中位数保守估计）。"""
    ho = HandoverProcess(HandoverConfig(), seed=3)
    truth = ho.outage_windows(DURATION)
    pred = ho.predict_windows(DURATION)
    assert len(truth) == len(pred)
    for (t0, _), (p0, pd) in zip(truth, pred):
        assert t0 == pytest.approx(p0, abs=1e-9), "预测时刻必须精确"
        assert pd == pytest.approx(ho.cfg.outage_mean_ms)


def test_pre_send_deadlines_precede_handover():
    """预发送截止时刻须早于切换时刻 δ=predict_lead_s。"""
    ho = HandoverProcess(HandoverConfig(predict_lead_s=5.0), seed=4)
    for t_ho, t_dl, _dur in ho.pre_send_deadlines(DURATION):
        assert t_dl == pytest.approx(t_ho - 5.0, abs=1e-9)
        assert t_dl < t_ho


def test_outage_duty_cycle_is_small():
    """停机占空比应在 1–2.5%（261.5 ms / 15 s）。"""
    ho = HandoverProcess(HandoverConfig(), seed=5)
    st = ho.stats(DURATION)
    assert 0.01 < st["duty_cycle"] < 0.025
    assert st["within_spec"]


def test_handover_seed_reproducible():
    """同种子产生相同中断序列，异种子不同。"""
    a = HandoverProcess(HandoverConfig(), seed=9).outage_windows(DURATION)
    b = HandoverProcess(HandoverConfig(), seed=9).outage_windows(DURATION)
    c = HandoverProcess(HandoverConfig(), seed=10).outage_windows(DURATION)
    assert np.allclose([x[1] for x in a], [x[1] for x in b])
    assert not np.allclose([x[1] for x in a], [x[1] for x in c])


def test_outage_mask_agrees_with_windows():
    """掩码为 True 的时隙必须落在某个中断窗口内。"""
    ho = HandoverProcess(HandoverConfig(), seed=6)
    t = np.arange(0, DURATION, DT)
    mask = ho.outage_mask(t, DURATION)
    wins = ho.outage_windows(DURATION)
    n_expected = sum(int(np.count_nonzero((t >= a) & (t < a + d * 1e-3)))
                     for a, d in wins)
    assert np.count_nonzero(mask) == n_expected


# =========================================================================
# W2.3 速率档位与迟滞
# =========================================================================
def _quality_series(n=20000, seed=0):
    """构造跨越门限的质量序列（用于档位判据测试）。"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    el = 10 + 45 * np.sin(np.pi * t) ** 2          # 10→55→10 度
    cn0 = 44 + 12 * np.sin(np.pi * t) + rng.normal(0, 0.6, n)
    return el, cn0


def test_rate_sequence_uses_only_defined_tiers():
    """档位序列取值必须属于 {0} ∪ tiers。"""
    cfg = RateConfig()
    el, cn0 = _quality_series()
    r = select_rate(el, cn0, cfg)
    allowed = set(cfg.tiers_bps) | {cfg.none_code}
    assert set(np.unique(r)).issubset(allowed)


def test_hysteresis_reduces_switching():
    """任务 2.3 核心验收：迟滞须显著降低切换次数。"""
    cfg = RateConfig()
    el, cn0 = _quality_series()
    rows = compare_hysteresis(el, cn0, cfg, dt_s=0.02)
    off, on = rows[0], rows[1]
    assert off["n_switch"] > on["n_switch"] * 5, \
        f"迟滞降幅不足：{off['n_switch']} → {on['n_switch']}"
    assert on["reduction_pct"] > 80.0
    assert on["chatter_per_s"] < off["chatter_per_s"]


def test_hysteresis_requires_margin_to_upgrade():
    """升档须越过门限 + 滞环余量；恰好踩线不应升档。"""
    cfg = RateConfig(hysteresis_db=1.5, hysteresis_deg=2.0)
    lo_el = cfg.el_thresholds_deg[1] + cfg.hysteresis_deg - 0.1  # 差一点点
    lo_cn0 = cfg.cn0_thresholds_db_hz[1] + cfg.hysteresis_db - 0.1
    el = np.array([20.0, 20.0, lo_el])
    cn0 = np.array([50.0, 50.0, lo_cn0])
    r = select_rate(el, cn0, cfg, hysteresis=True)
    assert r[-1] == r[1], "未越过滞环余量时不应升档"


def test_no_hysteresis_follows_thresholds_directly():
    """无迟滞时档位由双判据直接决定（min 规则）。"""
    cfg = RateConfig()
    # 仰角支持最高档，但 C/N0 只支持最低档 → 取保守方
    el = np.array([60.0])
    cn0 = np.array([cfg.cn0_thresholds_db_hz[0] + 0.1])
    r = select_rate(el, cn0, cfg, hysteresis=False)
    assert r[0] == cfg.tiers_bps[0], "双判据应取更保守的一方"


def test_unavailable_below_min_threshold():
    """仰角或 C/N0 低于最低门限 → 输出不可用码。"""
    cfg = RateConfig()
    el = np.array([cfg.el_thresholds_deg[0] - 1.0])
    cn0 = np.array([60.0])
    assert select_rate(el, cn0, cfg)[0] == cfg.none_code
    el2 = np.array([60.0])
    cn0_2 = np.array([cfg.cn0_thresholds_db_hz[0] - 1.0])
    assert select_rate(el2, cn0_2, cfg)[0] == cfg.none_code


def test_tier_occupancy_sums_to_one():
    """各档位占比之和（含不可用）应为 1。"""
    cfg = RateConfig()
    el, cn0 = _quality_series()
    r = select_rate(el, cn0, cfg)
    occ = tier_occupancy(r, cfg, dt_s=1.0)
    assert sum(o["fraction"] for o in occ) == pytest.approx(1.0, abs=1e-9)


# =========================================================================
# W2.4 链路预算与可用性
# =========================================================================
def test_fspl_increases_with_range():
    """FSPL 随斜距单调递增。"""
    d = np.array([600.0, 1000.0, 2000.0])
    f = free_space_path_loss_db(d, 2.0)
    assert np.all(np.diff(f) > 0)
    assert f[0] == pytest.approx(154.03, abs=0.1)


def test_atmospheric_loss_grows_at_low_elevation():
    """低仰角大气衰减更大。"""
    cfg = LinkConfig()
    el = np.array([10.0, 30.0, 90.0])
    a = atmospheric_loss_db(el, cfg)
    assert np.all(np.diff(a) < 0)
    assert a[2] == pytest.approx(cfg.atm_zenith_db, rel=1e-6)


def test_cn0_increases_with_elevation():
    """C/N0 随仰角升高（斜距缩短 + 大气衰减减小）。"""
    cfg = LinkConfig()
    el = np.array([10.0, 25.0, 40.0, 60.0])
    R, h = 6371.0, 600.0
    el_r = np.radians(el)
    d = np.sqrt((R + h) ** 2 - (R * np.cos(el_r)) ** 2) - R * np.sin(el_r)
    c = cn0_db_hz(d, el, cfg, rng=None)
    assert np.all(np.diff(c) > 0)
    assert 40.0 < c[0] < 70.0, "C/N0 量级应在数十 dBHz"


def test_availability_requires_all_three_conditions():
    """a(t) 三个条件缺一不可。"""
    el = np.array([5.0, 30.0, 30.0, 30.0])
    cn0 = np.array([50.0, 30.0, 50.0, 50.0])
    out = np.array([False, False, True, False])
    a = link_availability(el, cn0, out, 10.0, 45.0)
    assert list(a) == [False, False, False, True]


def test_availability_breakdown_attribution():
    """失效归因占比自洽（各分项在 [0,1]）。"""
    el = np.array([5.0, 30.0, 30.0, 30.0, 30.0])
    cn0 = np.array([50.0, 30.0, 50.0, 50.0, 50.0])
    out = np.array([False, False, True, False, False])
    d = availability_breakdown(el, cn0, out, 10.0, 45.0)
    for k in ("available_frac", "fail_elevation_frac", "fail_cn0_frac",
              "fail_outage_frac"):
        assert 0.0 <= d[k] <= 1.0
    # el[0] 仰角不足、cn0[1] 质量不足、out[2] 中断，余下两个可用
    assert d["available_frac"] == pytest.approx(0.4, abs=1e-9)


# =========================================================================
# W2.5 双通道资源
# =========================================================================
def test_frame_adequacy_judgement():
    """帧长充分性判据：560 bit 帧恰好能承载约 1 秒的 S2 语义码。"""
    # W1 实测 S2 上链语义码率 584 bps
    assert not frame_adequate(560, 584.0, 1.0)
    assert frame_adequate(560, 500.0, 1.0)
    assert frame_adequate(14000, 584.0, 1.0)


def test_frame_adequacy_reports_margin():
    """充分性报告须给出裕量与每帧可承载的周期数。"""
    cfg = BeidouConfig()
    d = frame_adequacy(584.0, cfg, period_s=1.0)
    assert d["required_bits"] == pytest.approx(584.0)
    assert d["global"]["adequate"] is False
    assert d["global"]["margin_bits"] == pytest.approx(560 - 584)
    assert d["global"]["periods_per_frame"] == pytest.approx(560 / 584, rel=1e-6)


def test_beidou_cannot_replace_main_channel():
    """准入频次约束下短报文无法替代 1 Hz 主通道（须给出缺口倍数）。"""
    cfg = BeidouConfig(max_frames_per_min=1.0)
    r = can_replace_main_channel(cfg, report_period_s=1.0)
    assert r["can_replace_main"] is False
    assert r["required_frames_per_min"] == pytest.approx(60.0)
    assert r["gap_factor"] == pytest.approx(60.0)


def test_beidou_admission_capacity_integer_frames():
    """准入容量按整数帧计（体现整数约束）。"""
    cfg = BeidouConfig(max_frames_per_min=1.0)
    cap = beidou_admission_capacity(cfg, window_s=60.0)
    assert cap["n_frames"] == pytest.approx(1.0)
    assert cap["max_rate_global_bps"] == pytest.approx(560 / 60.0, rel=1e-6)


def test_mip_structure_declares_variable_types():
    """混合整数结构须显式区分连续/整数变量与硬约束。"""
    m = DualChannelModel(SatelliteConfig(), BeidouConfig())
    s = m.mip_structure()
    assert "r(t)" in s["continuous_vars"]
    assert "n_B(t)" in s["integer_vars"]
    assert len(s["hard_constraints"]) >= 3
    assert s["relaxation_note"]


def test_dual_channel_summary_reads_single_source():
    """档位与帧长须来自 overhead.yaml（单一数据源）。"""
    ov = PARAMS / "overhead.yaml"
    sat = SatelliteConfig.from_yaml(ov)
    bd = BeidouConfig.from_yaml(PARAMS / "constellation.yaml")
    assert sat.tiers_bps == (400, 600, 1200, 2400)
    assert bd.frame_bits_region == 14000
    assert bd.frame_bits_global == 560
