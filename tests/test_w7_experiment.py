"""W7 对照实验测试：公平性 / 四组运行 / 贡献度分离 / 边界 / 双口径合规。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.onboard.recovery import (RecoveryConfig,
                                    run_with_recovery)  # noqa: E402
from uavsc.channel.handover import HandoverConfig  # noqa: E402
from uavsc.experiment.arms import (ARMS, ArmResult, four_layer_coverage,  # noqa: E402
                                   run_arm, run_all_arms, tune_static_phi,
                                   tune_theta, theta_of)
from uavsc.experiment.boundary import (  # noqa: E402
    feasibility_lower_bound, rate_sweep)
from uavsc.experiment.caliber import caliber_rates  # noqa: E402
from uavsc.experiment.capacity import slot_capacity_bits  # noqa: E402
from uavsc.experiment.compliance import (  # noqa: E402
    compliance_two_calibers, match_due_to_sent)
from uavsc.experiment.contrib import (  # noqa: E402
    block_bootstrap_ci, factorial_decomposition, paired_delta, segment_means,
    wilcoxon_paired)
from uavsc.experiment.fair import (FairConfig, arm_diff,  # noqa: E402
                                   load_fair_config, selfcheck_fairness)
from uavsc.loop import load_frozen_link  # noqa: E402
from uavsc.shared.formulation import OptParams  # noqa: E402

PARAMS = ROOT / "params"
TRAFFIC = PARAMS / "traffic.yaml"
DUR = 120.0


@pytest.fixture(scope="module")
def p():
    return OptParams.from_yaml(PARAMS / "w5_opt.yaml")


@pytest.fixture(scope="module")
def link():
    return load_frozen_link()


@pytest.fixture(scope="module")
def cfg():
    return load_fair_config()


# ====================================================================
# 7.8 模块：容量积分 / 双口径合规 / R7 修复
# ====================================================================
def test_slot_capacity_is_duration_weighted(link):
    """容量必须按可用时长积分，而非"整时隙可用/不可用"二元判定。"""
    cap = slot_capacity_bits(link, 1.0, 0.9)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    dt = float(np.asarray(link["t_s"])[1] - np.asarray(link["t_s"])[0])
    assert cap.size > 0
    # 总量自洽：Σ 时隙容量 = η · Σ 采样点 (rate · available) · Δt
    assert cap.sum() == pytest.approx(
        0.9 * float((rate * avail).sum()) * dt, rel=1e-6)
    # 存在"部分可用"的时隙：容量既非零也非本档满值（二元模型不会出现）
    full = 0.9 * rate.max() * 1.0
    mid = int(np.sum((cap > 1e-9) & (cap < full * 0.99)))
    assert mid > 0, "不应出现'要么 0 要么满档'的二元结果"


def test_integral_capacity_dominates_binary_model(link):
    """积分容量不得低于"整时隙可用/不可用"的二元容量（后者会低估）。"""
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    cap = slot_capacity_bits(link, 1.0, 0.9)
    n = cap.size
    binary = np.array([0.9 * rate[min(int(round(i * 1.0 / 0.02)),
                                      avail.size - 1)] * 1.0
                       if avail[min(int(round(i * 1.0 / 0.02)),
                                    avail.size - 1)] else 0.0
                       for i in range(n)])
    assert cap.sum() >= binary.sum() - 1e-6
    # 且二元模型判"零容量"的时隙里，积分模型应有一部分仍有容量
    zero_slots = np.flatnonzero(binary <= 1e-9)
    assert zero_slots.size > 0
    assert int(np.sum(cap[zero_slots] > 1e-9)) > 0


def test_match_due_to_sent_is_injective():
    """一次发出只能交割一次报送（不能重复计数）。"""
    pairs = match_due_to_sent([0, 1, 2, 3], [0.1, 1.2])
    sent = [s for _d, s in pairs if s is not None]
    assert len(sent) == len(set(sent))
    assert sum(1 for _d, s in pairs if s is None) == 2


def test_compliance_two_calibers_ordering():
    """宽松口径达标率不得低于严格口径。"""
    r = compliance_two_calibers(list(range(20)),
                                [x + 0.1 for x in range(15)])
    assert r.rate_lenient >= r.rate_strict
    assert r.caliber_delta == pytest.approx(r.rate_lenient - r.rate_strict)
    assert r.n_on_time <= r.n_within_deadline


def test_compliance_penalises_gap():
    """缺口超过 1 s 即判严格违例——这正是 R7 修复前漏掉的判据。"""
    r = compliance_two_calibers([0, 1, 2], [0.0, 1.0, 5.0],
                                period_s=1.0, backfill_deadline_s=5.0)
    assert r.n_on_time == 2          # 第三次迟了 3 s
    assert r.n_within_deadline == 3  # 但在补报期限内
    assert r.caliber_delta > 0


def test_recovery_r7_violations_counted(p, link):
    """R7：中断期跨过的报送时刻必须计入违例，不得恒为 0。"""
    r = run_with_recovery(p, link, HandoverConfig(), TRAFFIC,
                          RecoveryConfig(), seed=1)
    assert r["n_violations"] == r["n_violations_strict"]
    assert r["n_reg_due"] > 0
    assert 0.0 <= r["compliance_strict"] <= 1.0
    assert r["compliance_lenient"] >= r["compliance_strict"]
    # 违例可被中断解释：宽松口径（允许补报）应显著消解违例
    assert r["n_violations_lenient"] < r["n_violations_strict"]
    assert r["max_reg_gap_s"] <= RecoveryConfig().reg_backfill_deadline_s


# ====================================================================
# 7.1 公平性
# ====================================================================
def test_fair_config_shared_keys():
    c = load_fair_config()
    assert c.slot_s > 0 and c.compute_tops > 0
    assert c.utility_gauge == "deliverable"   # 与 W6.1 统一口径
    assert set(c.to_dict()) >= {"lt_seed", "traffic_seed", "compute_tops"}


def test_arm_diff_separates_mechanism_from_shared():
    base = FairConfig().to_dict()
    x = {**base, "distill": "S2", "alloc": "lyap", "theta": 1.0}
    y = {**base, "distill": "S0", "alloc": "static", "theta": 1.0}
    d = arm_diff(x, y)
    assert set(d["mechanism"]) == {"distill", "alloc"}
    assert d["shared"] == []


def test_selfcheck_flags_shared_difference():
    base = FairConfig().to_dict()
    ok = {k: {**base, "distill": s, "alloc": a}
          for k, (s, a) in {"a": ("S2", "lyap"), "c": ("S0", "static")}.items()}
    assert selfcheck_fairness(ok)["ok"]
    bad = dict(ok)
    bad["c"] = {**bad["c"], "compute_tops": 2.0}      # 偷偷改共享项
    out = selfcheck_fairness(bad)
    assert not out["ok"]
    assert "compute_tops" in out["inconsistent_shared"]


def test_caliber_rates_from_w1_measurement():
    """三口径码率必须来自 W1 实测，且在 W7 内部不得另写一份。"""
    r = caliber_rates()
    assert set(("S0", "S1", "S2")) <= set(r)
    assert r["S0"].total_bps > r["S1"].total_bps > r["S2"].total_bps
    # 与 W5 的 b_s2（S2 口径）一致
    for k, v in r["S2"].rates.items():
        assert v == pytest.approx(
            OptParams.from_yaml(PARAMS / "w5_opt.yaml").classes[k].b_s2,
            rel=1e-3)


# ====================================================================
# 7.2–7.5 四组运行
# ====================================================================
def test_arms_definitions_complete():
    assert set(ARMS) == {"a", "b", "c", "d1", "d2"}
    assert ARMS["a"].distill == "S2" and ARMS["a"].alloc == "lyap"
    assert ARMS["c"].distill == "S0" and ARMS["c"].alloc == "static"
    # 消融组与主组只差一项机制
    assert ARMS["d1"].distill == ARMS["a"].distill
    assert ARMS["d2"].alloc == ARMS["a"].alloc


def test_theta_of_normalises():
    assert theta_of(ARMS["a"]) == {"c": 1.0, "s": 1.0, "t": 1.0}
    assert theta_of(ARMS["a"].with_tuning(theta={"c": 0.5}))["c"] == 0.5


def test_a_beats_c_by_a_wide_margin(p, link, cfg):
    """核心对比：完整方案须显著优于无语义基线。"""
    ra = run_arm(ARMS["a"], p, link, TRAFFIC, cfg, duration_s=DUR)
    rc = run_arm(ARMS["c"], p, link, TRAFFIC, cfg, duration_s=DUR)
    assert ra.deliverable_utility > rc.deliverable_utility
    assert ra.s_compliance_strict > rc.s_compliance_strict
    assert rc.deliverable_utility == pytest.approx(0.0)


def test_a_within_online_complexity_budget(p, link, cfg):
    """在线复杂度预算：决策耗时 P99 不得超预算。"""
    ra = run_arm(ARMS["a"], p, link, TRAFFIC, cfg, duration_s=DUR)
    assert ra.within_budget, f"P99={ra.solve_ms_p99} > {ra.online_budget_ms}"


def test_static_tuning_improves_or_matches(p, link, cfg):
    """离线调优不得让静态臂变差（调优点至少不劣于 φ=1 起点）。"""
    base = run_arm(ARMS["d1"], p, link, TRAFFIC, cfg, duration_s=DUR)
    tuned = tune_static_phi(ARMS["d1"], p, link, TRAFFIC, cfg,
                            duration_s=DUR, budget=27)
    rt = run_arm(tuned, p, link, TRAFFIC, cfg, duration_s=DUR)
    assert rt.deliverable_utility >= base.deliverable_utility - 1e-9


def test_theta_tuning_is_nontrivial(p, link, cfg):
    """b 组的降频因子必须被真正调出来（不是停在 1.0 的稻草人）。"""
    tuned = tune_theta(ARMS["b"], p, link, TRAFFIC, cfg, duration_s=DUR)
    assert tuned.theta is not None
    th = theta_of(tuned)
    assert any(v < 1.0 - 1e-9 for v in th.values())
    assert tuned.tuned_evals <= cfg.offline_budget_evals


def test_theta_tuning_does_not_stick_at_infeasible_corner(p, link, cfg):
    """坐标下降不得卡死在 θ=1 的不可行角点。

    曾出现的真实缺陷：从 θ=1 出发时，任何**单坐标**移动都无法逃离
    不可行区（S1 需求是最低档容量的 20–70 倍），调优器于是错误地
    停在 θ=1、效用 0。故起点必须包含解析顶点与密度比例点。
    """
    tuned = tune_theta(ARMS["b"], p, link, TRAFFIC, cfg, duration_s=DUR)
    r = run_arm(tuned, p, link, TRAFFIC, cfg, duration_s=DUR)
    assert r.deliverable_utility > 0.0, "卡死在不可行角点"


def test_lexicographic_tie_break_in_compliance_mode(p, link, cfg):
    """词典序回归：达标率平局时必须按效用择优。

    曾出现的真实缺陷：用严格 ``>`` 比较达标率，网格里第一个恰好达标
    的点（把 θ_c/θ_t 压到 1e-4）被永久锁定。实测 R=120000 bps 时
    (b) 组效用被冻结在 0.3703，而 θ=1 可达 0.9703——同一达标率，
    差 2.6 倍。
    """
    import numpy as np
    from uavsc.experiment.boundary import make_regulatory_priority_tuner
    tuner = make_regulatory_priority_tuner(ARMS["b"], p, link, TRAFFIC, cfg,
                                           duration_s=90.0)
    lk = dict(link)
    lk["rate_bps"] = np.full_like(np.asarray(link["rate_bps"]),
                                  120000.0)
    spec = tuner(lk)
    r = run_arm(spec, p, link, TRAFFIC, cfg, duration_s=90.0,
                link_override=lk, collect_history=False)
    assert r.s_compliance_strict >= 0.95
    # 同样达标，效用不得停留在 0.37 量级
    assert r.deliverable_utility > 0.8, (
        f"词典序失效：达标 {r.s_compliance_strict} 但效用仅 "
        f"{r.deliverable_utility}")


def test_no_distillation_has_no_fidelity_knob(p, link, cfg):
    """S0/S1 口径没有语义提炼 ⇒ 不存在保真度旋钮，φ ≡ 1。"""
    rc = run_arm(ARMS["c"], p, link, TRAFFIC, cfg, duration_s=DUR)
    assert all(v == pytest.approx(1.0) for v in rc.history["phi"]["c"])
    # 且不应被 C6 算力约束卡住（算力预算是给提炼用的）
    assert np.asarray(rc.history["phi"]["t"]).size > 0


def test_run_all_arms_returns_all(p, link, cfg):
    res = run_all_arms(p, link, TRAFFIC, cfg, duration_s=60.0,
                       supplementary=False)
    assert set(res) == set(ARMS)
    for r in res.values():
        assert 0.0 <= r.deliverable_utility <= 1.0
        assert 0.0 <= r.feasible_frac <= 1.0


def test_regulatory_compliance_distinguishes_coverage_from_fidelity(p, link,
                                                                    cfg):
    """降频（覆盖率↓）不得被误判为"报送成功"。"""
    ra = run_arm(ARMS["a"], p, link, TRAFFIC, cfg, duration_s=DUR)
    assert ra.s_coverage == pytest.approx(1.0, abs=0.2)
    rb = run_arm(ARMS["b"].with_tuning(theta={"c": 0.05, "s": 0.01,
                                              "t": 0.01}),
                 p, link, TRAFFIC, cfg, duration_s=DUR)
    assert rb.s_coverage < 0.1
    assert rb.s_compliance_strict < 0.1   # 覆盖率不足 ⇒ 严格口径不达标


def test_four_layer_coverage_is_auditable():
    """7.2「四层指标完整」必须可审计：每项指标标明来源，不许假装产出。"""
    cov = four_layer_coverage()
    assert set(cov["layers"]) == {"控制侧", "监管侧", "任务侧", "系统侧"}
    assert cov["n_total"] == cov["n_arm"] + cov["n_proxy"] + cov["n_external"]
    assert cov["n_arm"] >= 8                      # 每层至少 2 项本层产出
    for row in cov["rows"]:
        if row["source"].startswith("external"):
            assert "W" in row["source"] and row["w7_field"] == "—"


def test_arm_result_control_metrics_are_distinct():
    """控制侧指标不得重复（曾出现 c_delivery_frac 与 c_cmd_success 同值）。"""
    f = set(ArmResult.__dataclass_fields__)
    for must in ("c_cmd_success", "c_latency_p95_s", "c_delivery_frac",
                 "s_field_completeness", "s_coverage"):
        assert must in f
    assert ARMS["a"].tuned_evals == 0             # lyap 臂无离线调优


# ====================================================================
# 7.6 贡献度分离
# ====================================================================
def test_paired_delta_and_segments():
    d = paired_delta({"obj": [1.0] * 16}, {"obj": [0.5] * 16})
    assert d.size == 16
    assert float(np.mean(d)) == pytest.approx(0.5)
    seg = segment_means(d, 8)
    assert seg.size == 8


def test_block_bootstrap_ci_brackets_truth():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.1, 600)
    lo, hi = block_bootstrap_ci(x, block=15, n_boot=400, seed=1)
    assert lo < 0.5 < hi


def test_wilcoxon_refuses_degenerate_samples():
    assert wilcoxon_paired(np.zeros(8)) == (None, None)
    assert wilcoxon_paired(np.array([0.1, 0.2])) == (None, None)
    st, pv = wilcoxon_paired(np.array([0.1] * 6))
    assert st is not None and 0.0 <= pv <= 1.0


def test_factorial_decomposition_identities(p, link, cfg):
    """交互效应的两种算法必须恒等（2×2 因子设计的内部一致性）。"""
    res = run_all_arms(p, link, TRAFFIC, cfg, duration_s=60.0,
                       supplementary=False)
    f = factorial_decomposition(res)
    assert f["interaction"] == pytest.approx(f["interaction_check"])
    # 2×2 恒等式：两主效应之和 = 总效应（交互项单独列出，不重复计入）
    assert f["semantic_main"] + f["alloc_main"] == pytest.approx(
        f["total"], abs=1e-9)


def test_factorial_decomposition_reports_missing_cell():
    out = factorial_decomposition({})
    assert out["semantic_main"] is None
    assert "无法分解" in out["note"]


def test_interaction_is_positive(p, link, cfg):
    """核心论断：两项机制互补（交互效应 > 0）。"""
    res = run_all_arms(p, link, TRAFFIC, cfg, duration_s=120.0,
                       supplementary=False)
    f = factorial_decomposition(res)
    assert f["interaction"] > 0, "交互效应为负 ⇒ 互补性论断不成立"
    assert f["semantic_main"] > f["alloc_main"]


# ====================================================================
# 7.7 性能边界
# ====================================================================
def test_rate_sweep_is_monotone_for_a(p, link, cfg):
    """(a) 组的达标率随速率单调不减（边界曲线可解释）。"""
    pts = rate_sweep(ARMS["a"], p, link, TRAFFIC, cfg, duration_s=90.0,
                     rates=(100.0, 400.0, 900.0, 2400.0, 12000.0))
    vals = [q.s_compliance_strict for q in pts]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_lower_bound_semantic_far_below_bit_level(p, link, cfg):
    """关键结论：语义方案的可行性速率下界远低于比特级方案。"""
    grid = (100.0, 300.0, 400.0, 600.0, 1200.0, 2400.0, 7200.0, 12000.0,
            33048.0, 80000.0, 120000.0)
    ra = rate_sweep(ARMS["a"], p, link, TRAFFIC, cfg, duration_s=90.0,
                    rates=grid)
    rc = rate_sweep(ARMS["c"], p, link, TRAFFIC, cfg, duration_s=90.0,
                    rates=grid)
    la = feasibility_lower_bound(ra, threshold=0.95)["lower_bound_bps"]
    lc = feasibility_lower_bound(rc, threshold=0.95)["lower_bound_bps"]
    assert la is not None and lc is not None
    assert la < 2400.0          # 落入极窄带工作区
    assert lc > 2400.0          # 比特级方案在极窄带内不可行
    assert lc / la >= 10.0


def test_lower_bound_reports_failure_honestly():
    """扫描范围内从未达标时，必须如实报告而不是编一个数。"""
    from uavsc.experiment.boundary import BoundaryPoint
    flat = [BoundaryPoint(r, "x", "x", 0.0, 0.0, 0.0, 0.0, 0.0)
            for r in (100.0, 400.0, 2400.0)]
    lb = feasibility_lower_bound(flat, metric="s_compliance_strict",
                                 threshold=0.95)
    assert lb["lower_bound_bps"] is None
    assert lb["reached"] is False
    assert "从未达到" in lb["note"]
