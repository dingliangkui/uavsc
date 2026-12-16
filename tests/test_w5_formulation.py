"""W5.1 形式化与 W5.7 代价模型测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsc.onboard.cost_model import ComputeCostModel
from uavsc.shared.formulation import OptParams
from uavsc.shared.formulation import (CLASSES,
                                      Decision,
                                      bits_of,
                                      cost_of,
                                      constraint_table,
                                      evaluate,
                                      project_feasible,
                                      relaxation_strategy,
                                      symbol_table,
                                      value_of)

PARAMS = Path(__file__).resolve().parents[1] / "params"


@pytest.fixture(scope="module")
def p():
    return OptParams.from_yaml(PARAMS / "w5_opt.yaml")


def test_seven_constraints_and_symbols(p):
    ct = constraint_table()
    assert len(ct) == 7
    assert [c["id"] for c in ct] == [f"C{i}" for i in range(1, 8)]
    assert len(symbol_table()) >= 6
    r = relaxation_strategy()
    assert "continuous" in r and "integer" in r and "why_hierarchical" in r


def test_coeffs_loaded_from_w4(p):
    """C1/C2 门限须与 W4 标定系数一致。"""
    assert p.coeffs.quant_b_hi == pytest.approx(6.6, abs=0.05)
    assert p.coeffs.compliance_base == pytest.approx(0.9257, abs=0.01)


def test_value_in_unit_range(p):
    for k in CLASSES:
        for phi in (0.0, 0.3, 0.7, 1.0):
            assert 0.0 <= value_of(p, k, phi) <= 1.0


def test_bits_scale_with_phi(p):
    assert bits_of(p, "c", 0.0) == 0.0
    assert bits_of(p, "c", 1.0) == pytest.approx(p.classes["c"].b_s2)


def test_c1_requires_min_fidelity(p):
    """φ_c 低于门限 → P_e^c>0 → C1 违反。"""
    phi = {"c": p.classes["c"].phi_min, "s": p.classes["s"].phi_min, "t": 1.0}
    assert evaluate(p, Decision(phi=phi), 1200, True, 1.5).feasible
    phi_bad = dict(phi, c=p.classes["c"].phi_min * 0.5)
    res = evaluate(p, Decision(phi=phi_bad), 1200, True, 1.5)
    assert not res.feasible and "C1:P_e^c>0" in res.violations


def test_bandwidth_binds_at_low_tier(p):
    """400 bps 无法承载满保真 t + 硬约束最小值。"""
    phi = {"c": p.classes["c"].phi_min, "s": p.classes["s"].phi_min, "t": 1.0}
    assert not evaluate(p, Decision(phi=phi), 400, True, 1.5).feasible
    assert evaluate(p, Decision(phi=dict(phi, t=0.0)), 400, True, 1.5).feasible


def test_outage_is_infeasible(p):
    """中断期（a=0）卫星容量为 0 → 连下界都不可行。"""
    phi = {"c": p.classes["c"].phi_min, "s": p.classes["s"].phi_min, "t": 0.0}
    assert not evaluate(p, Decision(phi=phi), 1200, False, 1.5).feasible


def test_project_feasible_restores_feasibility(p):
    phi = {"c": 1.0, "s": 1.0, "t": 1.0}
    out = project_feasible(p, phi, cap_bits=360.0, tops=1.5)
    assert evaluate(p, Decision(phi={k: float(out[i]) for i, k in
                                     enumerate(CLASSES)}),
                    400, True, 1.5).feasible


def test_cost_model_tradeoff_and_rknn(p):
    cm = ComputeCostModel(p)
    assert cm.cost("c", 1.0) > cm.cost("c", 0.0)
    hi = cm.max_fidelity("t", 1.5)
    assert 0.0 <= hi <= 1.0
    cur = cm.tradeoff_curve("t", 1.5, n=5)
    bits = [c["bits"] for c in cur]
    assert bits == sorted(bits)
    # RKNN 校正：放大 a → 同 φ 下算力更高
    cm2 = cm.with_rknn_correction({"t": {"a": 2.0}})
    assert cm2.cost("t", 1.0) > cm.cost("t", 1.0)
