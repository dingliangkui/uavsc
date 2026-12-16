"""W2.7 L(t) 联合状态机与冻结（M1）测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsc.channel.rate import RateConfig
from uavsc.channel.state import (LT_EVENT_FIELDS, LT_FIELDS, LTParams,
                                 LinkStateProcess, load_all_configs)

PARAMS = Path(__file__).resolve().parents[1] / "params"


@pytest.fixture(scope="module")
def cfgs():
    return load_all_configs(PARAMS)


@pytest.fixture(scope="module")
def proc(cfgs) -> LinkStateProcess:
    orbit, node, link, rate, ho, traffic = cfgs
    return LinkStateProcess(orbit, node, link, rate, ho, traffic,
                            LTParams(duration_s=300.0, dt_s=0.02,
                                     seed=20261012))


@pytest.fixture(scope="module")
def state(proc) -> dict:
    return proc.sample()


def test_state_contains_all_fields(state):
    """L(t) 须包含契约声明的全部字段。"""
    for k in LT_FIELDS:
        assert k in state, f"缺少字段 {k}"
    for k in LT_EVENT_FIELDS:
        assert k in state["events"], f"缺少事件字段 {k}"


def test_state_arrays_have_consistent_length(state):
    """除事件外，所有状态数组长度必须一致。"""
    n = state["meta"]["n_slot"]
    for k in LT_FIELDS:
        assert state[k].size == n, f"{k} 长度 {state[k].size} ≠ {n}"


def test_same_seed_is_bitwise_identical(cfgs):
    """M1 核心验收：同种子逐点可复现。"""
    orbit, node, link, rate, ho, traffic = cfgs
    p = LTParams(duration_s=120.0, dt_s=0.02, seed=42)
    a = LinkStateProcess(orbit, node, link, rate, ho, traffic, p).sample()
    b = LinkStateProcess(orbit, node, link, rate, ho, traffic, p).sample()
    for k in ("el_deg", "cn0_db_hz", "outage", "rate_bps", "available"):
        assert np.array_equal(a[k], b[k]), f"{k} 不可复现"


def test_different_seed_changes_result(cfgs):
    """不同种子须产生不同轨迹（否则种子未被真正使用）。"""
    orbit, node, link, rate, ho, traffic = cfgs
    a = LinkStateProcess(orbit, node, link, rate, ho, traffic,
                         LTParams(duration_s=120.0, dt_s=0.02, seed=1)).sample()
    b = LinkStateProcess(orbit, node, link, rate, ho, traffic,
                         LTParams(duration_s=120.0, dt_s=0.02, seed=2)).sample()
    assert not np.array_equal(a["cn0_db_hz"], b["cn0_db_hz"])


def test_version_hash_changes_with_params(cfgs):
    """版本哈希必须随任何输入参数变化（四组对照公平性的保证）。"""
    orbit, node, link, rate, ho, traffic = cfgs
    p1 = LTParams(duration_s=120.0, dt_s=0.02, seed=1)
    p2 = LTParams(duration_s=120.0, dt_s=0.02, seed=2)
    v1 = LinkStateProcess(orbit, node, link, rate, ho, traffic, p1).version
    v2 = LinkStateProcess(orbit, node, link, rate, ho, traffic, p2).version
    v3 = LinkStateProcess(orbit, node, link, rate, ho, traffic, p1).version
    assert v1 != v2, "不同种子应产生不同版本哈希"
    assert v1 == v3, "相同参数应产生相同版本哈希"


def test_rate_is_zero_during_outage(state):
    """中断期间档位必须置零（不可调度）。"""
    outage = state["outage"]
    rate = state["rate_bps"]
    assert np.all(rate[outage] == 0.0), "中断期间仍有非零档位"
    assert np.any(rate[~outage] > 0), "非中断期应有可用档位"


def test_available_implies_rate_positive(state):
    """可用时段必须有非零档位（否则可用性判据与档位判据不自洽）。"""
    avail = state["available"]
    rate = state["rate_bps"]
    # 允许极少边缘点：可用但档位为 0 的情况应为 0
    bad = np.count_nonzero(avail & (rate <= 0))
    assert bad <= 2, f"可用但无档位的时隙过多：{bad}"


def test_elevation_within_threshold_band(state, cfgs):
    """星座接力下仰角应落在 [门限, 上界] 区间内。"""
    _, _, _, rate_cfg, _, _ = cfgs
    el = state["el_deg"]
    assert el.min() >= rate_cfg.el_thresholds_deg[0] - 0.2
    assert el.max() <= 90.0


def test_freeze_and_load_roundtrip(proc, tmp_path):
    """冻结—加载往返：数组须逐点一致，元数据须完整。"""
    state = proc.sample()
    npz, js = proc.freeze(tmp_path, state, tag="lt_test")
    assert npz.exists() and js.exists()
    loaded = LinkStateProcess.load(npz)
    for k in LT_FIELDS:
        assert np.array_equal(loaded[k], state[k]), f"{k} 往返不一致"
    assert loaded["meta"]["version"] == proc.version
    assert loaded["meta"]["frozen"] is True
    assert "summary" in loaded["meta"]


def test_summary_reports_m1_metrics(state, proc):
    """汇总须包含 M1 验收所需指标。"""
    s = proc.summary(state)
    for k in ("version", "el_min_deg", "el_max_deg", "cn0_mean_db_hz",
              "outage_count", "outage_duty_cycle", "available_frac",
              "rate_mean_bps", "tier_occupancy", "pass_duration_s"):
        assert k in s
    assert 0.0 <= s["available_frac"] <= 1.0
    assert sum(t["fraction"] for t in s["tier_occupancy"]) == pytest.approx(
        1.0, abs=1e-9)


def test_pass_profile_is_a_single_pass(proc):
    """典型 pass 轮廓须单调升至过顶再下降，且两端接近门限。"""
    seg_t, seg_el = proc.pass_profile()
    assert seg_t.size > 10
    assert seg_el.max() > 20.0, "轮廓应含过顶"
    assert seg_el[0] <= proc.el_min_deg + 1.0
    assert seg_el[-1] <= proc.el_min_deg + 1.0
    i_max = int(np.argmax(seg_el))
    assert np.all(np.diff(seg_el[:i_max + 1]) >= -0.5), "上升段应基本单调"
    assert np.all(np.diff(seg_el[i_max:]) <= 0.5), "下降段应基本单调"


def test_constellation_relay_gives_continuous_coverage(cfgs):
    """星座接力模式下可用率须远高于单星几何（后者仅约 3% 占空比）。"""
    orbit, node, link, rate, ho, traffic = cfgs
    relay = LinkStateProcess(orbit, node, link, rate, ho, traffic,
                             LTParams(duration_s=600.0, dt_s=0.1,
                                      constellation_relay=True)).sample()
    single = LinkStateProcess(orbit, node, link, rate, ho, traffic,
                              LTParams(duration_s=600.0, dt_s=0.1,
                                       constellation_relay=False)).sample()
    r_relay = float(np.mean(relay["el_deg"] >= rate.el_thresholds_deg[0]))
    r_single = float(np.mean(single["el_deg"] >= rate.el_thresholds_deg[0]))
    assert r_relay > 0.95, "星座接力下应近乎连续覆盖"
    assert r_single < 0.5, "单星几何下占空比应很低"


def test_rate_config_from_loaded_params(cfgs):
    """档位配置须与 YAML 一致。"""
    _, _, _, rate_cfg, _, _ = cfgs
    assert rate_cfg.tiers_bps == (400.0, 600.0, 1200.0, 2400.0)
    assert rate_cfg.el_thresholds_deg[0] == pytest.approx(10.0)
    assert rate_cfg.hysteresis_db > 0
