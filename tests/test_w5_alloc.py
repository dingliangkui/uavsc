"""W5.3 / 5.5 / 5.6 / 5.4 测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsc.onboard.allocator import LyapunovConfig, run_lyapunov
from uavsc.onboard.recovery import RecoveryConfig, run_with_recovery
from uavsc.ground.drl import ACTIONS, POMDPConfig, run_drl
from uavsc.channel.handover import HandoverConfig
from uavsc.ground.library import build_library, queue_level_of
from uavsc.onboard.policy_runtime import RuntimePolicy
from uavsc.loop import load_frozen_link
from uavsc.shared.formulation import OptParams

PARAMS = Path(__file__).resolve().parents[1] / "params"


@pytest.fixture(scope="module")
def p():
    return OptParams.from_yaml(PARAMS / "w5_opt.yaml")


@pytest.fixture(scope="module")
def link():
    return load_frozen_link()


# ---- 5.3 ----------------------------------------------------------------
def test_lyapunov_single_step_time_well_below_schedule(p, link):
    r = run_lyapunov(p, link, PARAMS / "traffic.yaml",
                     LyapunovConfig(), seed=1, duration_s=150.0)
    assert r["solve_ms_p99"] < 100.0          # ≪ 调度周期下限
    assert r["feasible_frac"] > 0.85
    assert all(v >= 0.0 for v in r["mean_queue_bits"].values())


def test_lyapunov_infeasible_only_at_low_capacity(p, link):
    """不可行时隙只应出现在"时隙容量低于硬下界"的时隙。

    注意：容量按 20 ms 采样点的可用时长**积分**（与 W7 同口径），中断
    262 ms 的时隙仍有约 0.74 s 可用时长，其 ``available`` 为 True 但容量
    可能低于下界。故判据不能写成"不可行 ⇔ a=0"，而应写成"不可行 ⇒ 该
    时隙等效速率低于下界对应的速率"。
    """
    from uavsc.shared.formulation import CLASSES, bits_of
    r = run_lyapunov(p, link, PARAMS / "traffic.yaml",
                     LyapunovConfig(), seed=1, duration_s=150.0)
    min_bits = sum(bits_of(p, k, p.classes[k].phi_min) for k in CLASSES)
    hist = r["history"]
    bad = [(rate, avail) for rate, avail, ok
           in zip(hist["r_bps"], hist["available"], hist["feasible"])
           if not ok]
    # 全部不可行时隙的等效速率应低于"下界需求 ÷ 效率"
    for rate, _avail in bad:
        assert p.eta * rate < min_bits + 1.0
    assert len(bad) <= int(0.1 * r["n_slots"])


# ---- 5.5 ----------------------------------------------------------------
def test_recovery_presend_before_handover(p, link):
    rc = run_with_recovery(p, link, HandoverConfig(),
                           PARAMS / "traffic.yaml", RecoveryConfig(), seed=1)
    assert rc["n_presend"] > 0
    assert rc["n_backfill"] > 0
    assert rc["max_reg_gap_s"] <= RecoveryConfig().reg_backfill_deadline_s
    # R7 修复前这里断言 n_violations == 0，但 violations 恒为空列表（口径缺陷）。
    # 现按严格口径统计：中断期跨过的报送时刻，其时间缺口已发生，补报不能消除。
    assert rc["n_violations"] == rc["n_violations_strict"]
    assert rc["compliance_lenient"] >= rc["compliance_strict"]


def test_recovery_violations_attributable_to_outage(p, link):
    """R7：违例可被中断解释——宽松口径（允许补报）应基本消解违例。

    若违例不是中断造成的（例如容量模型错误），宽松口径也消解不掉。
    """
    rc = run_with_recovery(p, link, HandoverConfig(),
                           PARAMS / "traffic.yaml", RecoveryConfig(), seed=1)
    assert rc["n_violations_lenient"] < rc["n_violations_strict"]
    # 宽松口径下残留的"永未送达"应极少（≤ 1%）
    assert rc["n_violations_lenient"] <= 0.01 * rc["n_reg_due"]
    # 两类硬约束（s 间隔、c 时延）都要能被检出，而非只统计一类
    assert rc["n_violations_strict"] >= rc["n_c_violations"]
    assert rc["compliance_strict"] >= 0.95


# ---- 5.6 ----------------------------------------------------------------
def test_config_library_covers_w2_conditions(p):
    lib = build_library(p)
    cov = lib.coverage()
    assert cov["n_configs"] == 4 * 2 * 4 * 3
    assert cov["r_tiers"] == [400.0, 600.0, 1200.0, 2400.0]
    rt = RuntimePolicy(lib)
    out = rt.act(1200.0, True, {"c": 0.0, "s": 500.0, "t": 500.0}, 1.5)
    assert all(0.0 <= v <= 1.0 for v in out["phi"].values())


def test_runtime_lookup_far_faster_than_solve(p):
    lib = build_library(p)
    rt = RuntimePolicy(lib)
    bm = rt.benchmark(n=2000)
    assert bm["us_mean"] < 1000.0             # 微秒级，远低于 SLSQP 毫秒级


def test_queue_level_discretization():
    assert queue_level_of(0.0, 1000.0) == 0
    assert queue_level_of(5000.0, 1000.0) == 3


# ---- 5.4 ----------------------------------------------------------------
def test_pomdp_action_space_and_learning(p, link):
    d = run_drl(p, link, PARAMS / "traffic.yaml",
                POMDPConfig(episodes=30, slots_per_episode=120), seed=1)
    assert d["n_actions"] == len(ACTIONS) == 10
    assert d["n_states"] >= 1
    # 训练后段奖励应不低于最早期（学习有效）
    assert np.mean(d["rewards_hist"][-5:]) >= np.mean(d["rewards_hist"][:5])
