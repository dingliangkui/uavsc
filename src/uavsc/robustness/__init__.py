"""W6 收敛性与鲁棒性验证。

对应排期 W6 的五项任务：

* :mod:`~uavsc.robustness.convergence`        —— 6.1 收敛性与最优性间隙
* :mod:`~uavsc.robustness.perturb`            —— 6.2 链路状态敏感性
* :mod:`~uavsc.robustness.compute_scan`       —— 6.3 算力档位三边权衡
* :mod:`~uavsc.robustness.beidou_sensitivity` —— 6.4 北斗短报文四参数敏感性
* :mod:`~uavsc.robustness.stress`             —— 6.5 极端工况压力测试

本包只做"验证与敏感性分析"，不改变 W5 的算法实现；全部输入取自 W2 冻结的
L(t) 与 W5 的参数（``params/w5_opt.yaml``），保证与四组对照实验同源。
"""

from __future__ import annotations

from uavsc.robustness.beidou_sensitivity import (BeidouSensitivity,
                                                 applicability_boundary,
                                                 four_parameter_scan)
from uavsc.robustness.compute_scan import (DEFAULT_TIERS, c6_feasibility,
                                           fidelity_upper_bounds,
                                           min_tops_for_full_fidelity,
                                           scan_compute_tiers,
                                           uniform_fidelity_sweep)
from uavsc.robustness.convergence import (algorithm_comparison,
                                          convergence_report,
                                          drl_sample_efficiency,
                                          offline_objective_curve,
                                          optimality_gap)
from uavsc.robustness.perturb import (PerturbSpec, link_metrics,
                                      perturb_family, perturb_link)
from uavsc.robustness.stress import (STRESS_PROFILE, StressStage,
                                     build_stress_link, detect_failure_slots,
                                     run_stress)

__all__ = [
    "convergence_report", "optimality_gap", "offline_objective_curve",
    "drl_sample_efficiency", "algorithm_comparison",
    "PerturbSpec", "perturb_link", "perturb_family", "link_metrics",
    "scan_compute_tiers", "fidelity_upper_bounds", "c6_feasibility",
    "uniform_fidelity_sweep", "min_tops_for_full_fidelity", "DEFAULT_TIERS",
    "BeidouSensitivity", "four_parameter_scan", "applicability_boundary",
    "StressStage", "STRESS_PROFILE", "build_stress_link",
    "detect_failure_slots", "run_stress",
]
