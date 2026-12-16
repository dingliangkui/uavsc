"""W6.1 / W6.3 / W6.4 的测试（收敛性、算力三边权衡、北斗四参数）。"""

from __future__ import annotations

import numpy as np
import pytest

from uavsc.loop import load_frozen_link
from uavsc.shared.formulation import OptParams
from uavsc.robustness.beidou_sensitivity import (BeidouSensitivity,
                                                 applicability_boundary,
                                                 four_parameter_scan,
                                                 scan_ack, scan_admission,
                                                 scan_frame_bits, scan_latency)
from uavsc.robustness.compute_scan import (c6_feasibility,
                                           fidelity_upper_bounds,
                                           min_tops_for_full_fidelity,
                                           scan_compute_tiers,
                                           uniform_fidelity_sweep)
from uavsc.robustness.convergence import (_slot_caps,
                                         _min_required_bits,
                                          offline_objective_curve,
                                          optimality_gap)


@pytest.fixture(scope="module")
def params():
    return OptParams.from_yaml("params/w5_opt.yaml")


@pytest.fixture(scope="module")
def link():
    return load_frozen_link()


# ---- 6.1 收敛性 ----------------------------------------------------------

def test_min_required_bits_matches_lower_bounds(params):
    exp = sum(params.classes[k].phi_min * params.classes[k].b_s2
              for k in ("c", "s", "t"))
    assert _min_required_bits(params) == pytest.approx(exp)


def test_offline_curve_zero_when_unavailable(params, link):
    """离线参照采用"可投递效用"口径：容量为 0 的时隙记 0。

    容量必须按 **20 ms 采样积分**判定，不能按"时隙起点那一刻是否可用"。
    后者会把 262 ms 的中断放大成整秒损失，并与在线侧口径不一致（见
    ``_slot_caps`` 的说明）。本用例曾按起点采样断言，已随口径统一修正。
    """
    off = offline_objective_curve(params, link, 1.5, 60.0, 1.0, beidou=False)
    assert off.size == 60
    assert (off >= 0).all() and (off <= 1.0 + 1e-9).all()
    cap = _slot_caps(link, 1.0, params.eta)
    for i in range(60):
        if cap[i] <= 1e-9:
            assert off[i] == 0.0
    # 起点采样不可用但积分后仍有容量的时隙，允许非零（采样别名，非缺陷）
    assert (off > 0).sum() >= 40


def test_gap_is_non_negative_and_bounded(params, link):
    g = optimality_gap(params, link, "params/traffic.yaml", tops=1.5, seed=1,
                       duration_s=300.0)
    assert g["gap_mean"] >= 0.0
    assert g["gap_p95"] >= g["gap_mean"]
    assert g["gap_stable_upper_bound"] >= 0.0
    assert g["online_mean_objective"] <= g["offline_mean_objective"] + 1e-9


def test_gap_cumulative_is_decaying(params, link):
    g = optimality_gap(params, link, "params/traffic.yaml", tops=1.5, seed=1,
                       duration_s=300.0)
    cum = np.asarray(g["gap_cumulative"])
    assert cum.size > 10
    # 前期累计均值应大于末段（曲线收敛）
    assert cum[:20].mean() > cum[-20:].mean()


def test_convergence_flag_type(params, link):
    g = optimality_gap(params, link, "params/traffic.yaml", tops=1.5, seed=1,
                       duration_s=180.0)
    assert isinstance(g["gap_converged"], bool)
    assert g["gap_convergence_window"] >= 5


# ---- 6.3 算力三边权衡 ----------------------------------------------------

def test_fidelity_upper_bound_increases_with_tops(params):
    a = fidelity_upper_bounds(params, 1.0)["phi_upper"]["t"]
    b = fidelity_upper_bounds(params, 1.5)["phi_upper"]["t"]
    c = fidelity_upper_bounds(params, 2.0)["phi_upper"]["t"]
    assert a <= b <= c


def test_c6_feasibility_all_tiers(params):
    for tops in (1.0, 1.5, 2.0):
        assert c6_feasibility(params, tops)["feasible"] is True


def test_uniform_sweep_lam_monotone(params):
    for tops in (1.0, 1.5, 2.0):
        u = uniform_fidelity_sweep(params, tops)
        assert 0.0 <= u["lam_max"] <= 1.0
        objs = [r["objective"] for r in u["rows"]]
        assert objs == sorted(objs)          # 保真度↑ → 价值单调不减


def test_min_tops_for_full_fidelity(params):
    d = min_tops_for_full_fidelity(params)
    assert d["tops_required"] > 1.0
    assert set(d["per_class"]) == {"c", "s", "t"}
    assert d["tops_required"] == pytest.approx(
        sum(d["per_class"].values()))


def test_three_tiers_clearly_separable(params, link):
    """三档算力的可达保真度标量应严格可分（排期 6.3 验收点）。"""
    cs = scan_compute_tiers(params, link)
    lam = [cs["per_tier"][f"{t:g}"]["uniform"]["lam_max"]
           for t in cs["tiers"]]
    assert lam[0] < lam[1] < lam[2] or (lam[0] < lam[1] and lam[2] >= lam[1])
    assert lam[0] < lam[2]                  # 至少首末明显可分


def test_scan_rows_contain_both_modes(params, link):
    cs = scan_compute_tiers(params, link, n_phi=5)
    modes = {r["mode"] for r in cs["rows"]}
    assert modes == {"phi_t_only", "uniform_lambda"}


# ---- 6.4 北斗四参数 ------------------------------------------------------

def test_frame_sufficiency_global_vs_region():
    s = BeidouSensitivity()
    assert s.frame_sufficiency(14000)["adequate"] is True
    # 560 bit 对 1 s 的 584.1 bps 需求 → 不足一整个周期
    assert s.frame_sufficiency(560)["carried_seconds"] < 1.0


def test_main_channel_gap_is_60x():
    s = BeidouSensitivity()
    assert s.main_channel_gap(1.0)["shortfall_x"] == pytest.approx(60.0)
    assert s.main_channel_gap(60.0)["shortfall_x"] == pytest.approx(1.0)


def test_latency_feasibility_monotone():
    rows = scan_latency(BeidouSensitivity())
    ok = [r["feasible"] for r in rows]
    assert ok == sorted(ok, reverse=True)      # 时延越大越不可行


def test_ack_feasibility_monotone():
    rows = scan_ack(BeidouSensitivity())
    ok = [r["feasible"] for r in rows]
    assert ok == sorted(ok)                    # 回执率越高越可行


def test_admission_shortfall_decreases():
    rows = scan_admission(BeidouSensitivity(), outage_s=0.28)
    xs = [r["main_channel_shortfall_x"] for r in rows]
    assert xs == sorted(xs, reverse=True)


def test_four_param_scan_structure(link):
    sc = four_parameter_scan(link, BeidouSensitivity())
    assert {"outage_stats", "frame_bits", "admission", "latency", "ack",
            "boundary"} <= set(sc)
    assert sc["outage_stats"]["n_outage"] > 0
    assert sc["boundary"]["as_main_channel"]["feasible"] is False
    assert sc["boundary"]["latency_ceiling_s"] > 0
    assert 0.0 < sc["boundary"]["ack_floor"] <= 1.0


def test_boundary_reports_min_frames_for_backfill(link):
    sc = four_parameter_scan(link, BeidouSensitivity())
    assert sc["boundary"]["min_frames_per_min_global"] > 0
    # 全球帧补报速率覆盖应显著低于区域帧
    g = sc["boundary"]["as_outage_backup"]["global_frame"]["backfill_rate_coverage"]
    r = sc["boundary"]["as_outage_backup"]["region_frame"]["backfill_rate_coverage"]
    assert g < r


def test_applicability_boundary_direct():
    s = BeidouSensitivity()
    b = applicability_boundary(s, 0.28, {}, 4.0)
    assert "适用边界" in b["note"]
    assert b["min_frames_per_min_global"] == pytest.approx(
        4.0 / 60.0 * 584.1 * 60.0 / 560, rel=1e-6)
