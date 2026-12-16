"""W6.2 / W6.5 链路扰动与压测的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from uavsc.channel.handover import HandoverConfig
from uavsc.channel.rate import RateConfig
from uavsc.channel.state import load_all_configs
from uavsc.loop import load_frozen_link
from uavsc.shared.formulation import OptParams
from uavsc.robustness.perturb import (PerturbSpec, link_metrics,
                                      perturb_family, perturb_link)
from uavsc.robustness.stress import (STRESS_PROFILE, StressStage,
                                     build_stress_link, detect_failure_slots,
                                     run_stress)


@pytest.fixture(scope="module")
def link():
    return load_frozen_link()


@pytest.fixture(scope="module")
def params():
    return OptParams.from_yaml("params/w5_opt.yaml")


@pytest.fixture(scope="module")
def w2cfg():
    """与冻结件同源的 W2 配置（rate/handover）。"""
    _, _, _, rate_cfg, ho_cfg, _ = load_all_configs("params")
    return rate_cfg, ho_cfg


# ---- perturb -------------------------------------------------------------

def test_baseline_spec_is_identity(link, w2cfg):
    lk = perturb_link(link, PerturbSpec("baseline"), *w2cfg)
    assert np.allclose(lk["rate_bps"], link["rate_bps"])
    assert np.array_equal(lk["available"], link["available"])
    assert np.array_equal(lk["outage"], link["outage"])


def test_baseline_flag():
    assert PerturbSpec("baseline").is_baseline
    assert not PerturbSpec("x", hysteresis_scale=0.5).is_baseline
    assert not PerturbSpec("x", cn0_offset_db=-1.0).is_baseline


def test_weakening_hysteresis_increases_switches(link, w2cfg):
    """D1：迟滞削弱 → 档位切换次数显著增加（抖档）。"""
    rc, hc = w2cfg
    a = link_metrics(perturb_link(link, PerturbSpec("a"), rc, hc), rc)
    b = link_metrics(perturb_link(link, PerturbSpec("b", hysteresis_scale=0.1),
                                  rc, hc), rc)
    assert b["n_switch"] > a["n_switch"]


def test_shorter_period_increases_outage_frequency(link, w2cfg):
    """D2：切换周期缩短 → 单位时间中断次数上升。"""
    rc, hc = w2cfg
    a = link_metrics(perturb_link(link, PerturbSpec("a"), rc, hc), rc)
    b = link_metrics(perturb_link(link, PerturbSpec("b", outage_period_scale=0.25),
                                  rc, hc), rc)
    assert b["n_outage"] > a["n_outage"]
    assert b["outage_per_min"] > a["outage_per_min"]


def test_longer_outage_raises_duty_cycle(link, w2cfg):
    """D3：中断时长放大 → 中断占空比上升。"""
    rc, hc = w2cfg
    a = link_metrics(perturb_link(link, PerturbSpec("a"), rc, hc), rc)
    b = link_metrics(perturb_link(link, PerturbSpec("b", outage_duration_scale=3.0),
                                  rc, hc), rc)
    assert b["outage_frac"] > a["outage_frac"]


def test_pin_tier_forces_lowest_tier(link, w2cfg):
    rc, hc = w2cfg
    lk = perturb_link(link, PerturbSpec("pin", pin_tier_bps=400.0), rc, hc)
    r = np.asarray(lk["rate_bps"])
    assert set(np.unique(r)) <= {0.0, 400.0}


def test_cn0_offset_reduces_availability(link, w2cfg):
    rc, hc = w2cfg
    a = link_metrics(perturb_link(link, PerturbSpec("a"), rc, hc), rc)
    b = link_metrics(perturb_link(link, PerturbSpec("b", cn0_offset_db=-8.0),
                                  rc, hc), rc)
    assert b["available_frac"] < a["available_frac"]


def test_perturb_is_reproducible(link):
    s = PerturbSpec("r", outage_period_scale=0.4, outage_duration_scale=2.0)
    x = perturb_link(link, s, RateConfig(), HandoverConfig(), seed=7)
    y = perturb_link(link, s, RateConfig(), HandoverConfig(), seed=7)
    assert np.array_equal(x["rate_bps"], y["rate_bps"])
    assert np.array_equal(x["outage"], y["outage"])


def test_perturb_family_size_and_levels():
    fam = perturb_family(level=3)
    assert len(fam) == 1 + 3 * 3
    assert fam[0].is_baseline
    names = [s.name for s in fam]
    assert any("D1" in n for n in names)
    assert any("D2" in n for n in names)
    assert any("D3" in n for n in names)


def test_metrics_keys(link):
    m = link_metrics(link, RateConfig())
    assert {"available_frac", "outage_frac", "n_outage", "n_switch",
            "switch_per_min", "tier_occupancy"} <= set(m)


# ---- stress --------------------------------------------------------------

def test_stress_profile_is_composite():
    assert len(STRESS_PROFILE) == 3
    assert all(s.pin_tier_bps == 400.0 for s in STRESS_PROFILE)
    # 恶化单调（偏置更负、周期更短、时长更长）
    offs = [s.cn0_offset_db for s in STRESS_PROFILE]
    assert offs == sorted(offs, reverse=True)


def test_build_stress_link_pins_lowest_tier(link):
    from uavsc.channel.state import load_all_configs as _lac
    _, _, _, rc, hc, _ = _lac("params")
    lk, segs = build_stress_link(link, rc, hc, 1)
    assert len(segs) == 3
    r = np.asarray(lk["rate_bps"])
    assert set(np.unique(r)) <= {0.0, 400.0}


def test_build_stress_link_worsens_availability(link):
    from uavsc.channel.state import load_all_configs as _lac
    _, _, _, rc, hc, _ = _lac("params")
    lk, segs = build_stress_link(link, rc, hc, 1)
    av = [s["available_frac"] for s in segs]
    assert av[0] >= av[2]           # 末段最差
    assert segs[-1]["outage_frac"] > segs[0]["outage_frac"]


def test_detect_failure_slots_attributes_cause(link, params):
    lk, segs = build_stress_link(link, RateConfig(), HandoverConfig(), 1)
    f = detect_failure_slots(params, lk, segs)
    assert f["n_failure_slots"] > 0
    assert set(f["by_cause"]) <= {"中断期容量归零", "档位过低容量不足"}
    assert f["min_bits_required"] > 0
    assert f["c3_compliance_upper_bound"] == pytest.approx(f["available_frac"])
    assert f["first_failure"] is not None


def test_run_stress_returns_structure(link, params):
    r = run_stress(params, link, "params/traffic.yaml", RateConfig(),
                   HandoverConfig(), seed=1, duration_s=120.0)
    assert r["failure"]["n_failure_slots"] >= 0
    assert 0.0 <= r["allocation_only"]["feasible_frac"] <= 1.0
    # R7 修复后：压力工况下硬约束违例**必须**被检出（旧口径恒为 0，掩盖问题）
    assert r["with_recovery"]["n_violations"] > 0
    assert r["with_recovery"]["n_violations_lenient"] < \
        r["with_recovery"]["n_violations_strict"]
    assert "caveat" in r["with_recovery"]


def test_stress_is_reproducible(link, params):
    a = run_stress(params, link, "params/traffic.yaml", RateConfig(),
                   HandoverConfig(), seed=3, duration_s=120.0)
    b = run_stress(params, link, "params/traffic.yaml", RateConfig(),
                   HandoverConfig(), seed=3, duration_s=120.0)
    assert a["failure"]["n_failure_slots"] == b["failure"]["n_failure_slots"]
    assert a["allocation_only"]["mean_objective"] == pytest.approx(
        b["allocation_only"]["mean_objective"])
