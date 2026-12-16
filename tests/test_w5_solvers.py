"""W5.2 分层求解器测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsc.ground.hierarchical import hierarchical_solve, joint_solve
from uavsc.shared.formulation import OptParams

PARAMS = Path(__file__).resolve().parents[1] / "params"


@pytest.fixture(scope="module")
def p():
    return OptParams.from_yaml(PARAMS / "w5_opt.yaml")


@pytest.mark.parametrize("r", [600.0, 1200.0, 2400.0])
def test_hierarchical_feasible_at_high_tiers(p, r):
    h = hierarchical_solve(p, r, True, 1.5)
    assert h["result"].feasible
    assert 0.0 <= h["result"].objective <= 1.0


def test_hierarchical_saturates_at_high_capacity(p):
    """资源充裕时：φ_c 因价值平坦停在门限，φ_s/φ_t 升至满保真。"""
    h = hierarchical_solve(p, 2400, True, 2.0)
    phi = h["decision"].phi
    assert phi["c"] <= p.classes["c"].phi_min + 0.02
    assert phi["s"] >= 0.99 and phi["t"] >= 0.99
    assert h["result"].objective > 0.96


def test_command_fidelity_at_min_when_binding(p):
    """资源受限时应把 φ_c 压到下界（不浪费带宽在平坦价值区）。"""
    h = hierarchical_solve(p, 400, True, 1.5)
    assert h["decision"].phi["c"] <= p.classes["c"].phi_min + 0.02


def test_hierarchical_faster_than_joint(p):
    """分层耗时显著低于联合网格搜索。"""
    h = hierarchical_solve(p, 400, True, 1.5)
    j = joint_solve(p, 400, True, 1.5, grid=30)
    assert h["solve_time_ms"] < j["solve_time_ms"]
    assert h["n_eval"] < j["n_eval"]


def test_hierarchical_quality_no_worse_than_grid(p):
    """内层为连续精确解 → 目标值不低于联合网格（离散化损失在联合一侧）。"""
    h = hierarchical_solve(p, 400, True, 1.5)
    j = joint_solve(p, 400, True, 1.5, grid=30)
    assert h["result"].objective >= (j["result"].objective - 1e-6)


def test_low_tier_degrades_task_not_command(p):
    """400 bps 时牺牲 t 保平台与指令（保障型语义）。"""
    h = hierarchical_solve(p, 400, True, 1.5)
    phi = h["decision"].phi
    assert phi["c"] >= p.classes["c"].phi_min - 1e-6
    assert phi["s"] >= p.classes["s"].phi_min - 1e-6
    assert phi["t"] < 1.0


def test_compute_tier_changes_optimum(p):
    """算力档越低，任务保真度越受限（C6 生效）。"""
    lo = hierarchical_solve(p, 2400, True, 1.0)
    hi = hierarchical_solve(p, 2400, True, 2.0)
    assert lo["decision"].phi["t"] <= hi["decision"].phi["t"] + 1e-6
