"""W7.7 性能边界与可行性速率下界（M3 的核心量化产物）。

要回答的问题
------------
"语义手段是否必要"不能只靠一组场景下的对比数值回答——在那个场景里
(a) 赢，可能只是因为那个场景恰好对语义方案有利。真正有说服力的证据是
**边界**：把速率一路降下去，看各方案在哪里崩，崩的形态是什么。

本模块在冻结 L(t) 上把**速率整段替换为常值 R**（保留可用性序列与
中断窗口不变），从 100 bps 扫到 63933 bps（S0 全量需求），得到：

* 各组的**性能边界曲线**：任务价值 / 监管达标率 vs 速率 R；
* **可行性速率下界** ``R*``：使某组达标率首次达到阈值的最小速率。

为什么"下界"必须分开给
----------------------
* ``R*_a``（语义方案）：(a) 组维持监管达标率 ≥ 阈值的最小速率；
* ``R*_b``（比特级方案）：(b) 组维持同一阈值的最小速率；
* ``R*_c``（无语义基线）：(c) 组的最小速率（无参数可调，即其原始需求）。

若 ``R*_b`` / ``R*_c`` 远高于 2400 bps 的链路最高档，则结论明确：
**在极窄带区间内，比特级方案无论怎么分配都守不住 C3，语义手段是必需的
而非可选的**。这就是任务书要求的"可行性速率下界数值"及其物理含义。

注意：扫描时**速率整段常值化**是一个有意的简化——它剥离了档位随机性，
把"速率"变成单一可控变量，便于读边界；随机档位下的结论由
``arms.run_all_arms`` 在真实冻结轨迹上给出，两者互为交叉验证。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uavsc.experiment.arms import ArmSpec, run_arm
from uavsc.experiment.fair import FairConfig

__all__ = ["BoundaryPoint", "rate_sweep", "feasibility_lower_bound",
           "DEFAULT_RATE_GRID", "boundary_table"]

#: 扫描速率网格（bps）。上界取 S0 全量需求 63933，保证无语义组也有可行区间。
DEFAULT_RATE_GRID: tuple[float, ...] = (
    100.0, 200.0, 300.0, 400.0, 600.0, 900.0, 1200.0, 1800.0, 2400.0,
    3600.0, 4800.0, 7200.0, 12000.0, 20000.0, 33048.0, 48000.0, 63933.0,
    80000.0, 120000.0)

#: 达标阈值（监管报送达标率）
DEFAULT_THRESHOLD: float = 0.95


@dataclass
class BoundaryPoint:
    """边界曲线上的一个点。"""

    rate_bps: float
    key: str
    label: str
    utility: float
    feasible_frac: float
    s_compliance_strict: float
    s_compliance_lenient: float
    c_cmd_success: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _const_rate_link(link: dict, r_bps: float) -> dict:
    """把冻结 L(t) 的速率整段替换为常值，其余（可用性/仰角/中断）不变。"""
    out = dict(link)
    out["rate_bps"] = np.full_like(np.asarray(link["rate_bps"],
                                              dtype=np.float64),
                                   float(r_bps))
    return out


def rate_sweep(spec: ArmSpec, params: OptParams, link: dict, traffic_path,
               cfg: FairConfig, *, rates=DEFAULT_RATE_GRID,
               duration_s: float | None = None,
               retune=None) -> list[BoundaryPoint]:
    """在常值速率网格上跑一组，返回边界曲线。

    ``retune``：可选的可调用对象 ``f(lk_override) -> ArmSpec``，用于
    **逐速率点重新调优**静态参数。求"监管优先"下的可行性下界时必需——
    否则调优器在高速率点选出的 θ 会直接搬到低速率点，得到的不是边界
    而是某一条固定参数曲线。
    """
    pts: list[BoundaryPoint] = []
    for r in rates:
        lk = _const_rate_link(link, r)
        s = retune(lk) if retune is not None else spec
        res = run_arm(s, params, link, traffic_path, cfg,
                      duration_s=duration_s,
                      link_override=lk, collect_history=False)
        pts.append(BoundaryPoint(
            rate_bps=float(r), key=spec.key, label=spec.label,
            utility=res.deliverable_utility, feasible_frac=res.feasible_frac,
            s_compliance_strict=res.s_compliance_strict,
            s_compliance_lenient=res.s_compliance_lenient,
            c_cmd_success=res.c_cmd_success))
    return pts


def feasibility_lower_bound(pts: list[BoundaryPoint], *,
                            metric: str = "s_compliance_strict",
                            threshold: float = DEFAULT_THRESHOLD
                            ) -> dict:
    """首次达到阈值的**最小**速率（可行性下界）。

    采用"从低到高扫描、首次达标"而非"取最大"，因为我们关心的是
    **在最低多快的链路上还能守住**——这才是"下界"的物理含义。
    曲线非单调时（理论上不应出现，实现误差会导致）取首次达标点并标注。
    """
    xs = sorted(pts, key=lambda p: p.rate_bps)
    hit = None
    monotone = True
    prev = -np.inf
    for p in xs:
        v = getattr(p, metric)
        if v + 1e-12 < prev - 1e-9:
            monotone = False
        prev = max(prev, v)
        if hit is None and v >= threshold - 1e-12:
            hit = p
    above = max((getattr(p, metric) for p in xs), default=0.0)
    return {
        "metric": metric, "threshold": threshold,
        "lower_bound_bps": float(hit.rate_bps) if hit else None,
        "point": hit.to_dict() if hit else None,
        "reached": hit is not None,
        "max_rate_tested": float(xs[-1].rate_bps) if xs else None,
        "max_value": float(above),
        "monotone": monotone,
        "note": ("" if hit else
                 f"在扫描范围内（≤{xs[-1].rate_bps:.0f} bps）从未达到 "
                 f"{metric} ≥ {threshold}；实测最大仅 {above:.3f}"),
    }


def make_regulatory_priority_tuner(spec, params, link, traffic_path, cfg, *,
                                   duration_s=None):
    """构造"监管优先"的逐点调优器：钉住 θ_s = 1，最大化监管达标率。

    这是 7.7 要求的口径——考察的是"**即使优先让码率给监管报送**，
    比特级方案是否守得住 C3"，而不是"把码率让给效用最高的业务"。
    """

    def _retune(lk_override):
        from uavsc.experiment.arms import tune_theta
        return tune_theta(spec, params, lk_override, traffic_path, cfg,
                          pin={"s": 1.0}, objective="compliance",
                          duration_s=duration_s)

    return _retune


def boundary_table(res_by_arm: dict[str, list[BoundaryPoint]], *,
                   metric: str = "s_compliance_strict",
                   threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    """把多组的边界汇总成表（每组一行）。"""
    rows: list[dict] = []
    for k, pts in res_by_arm.items():
        lb = feasibility_lower_bound(pts, metric=metric, threshold=threshold)
        rows.append({"key": k,
                     "label": pts[0].label if pts else k,
                     **{kk: vv for kk, vv in lb.items()
                        if kk != "point"}})
    return rows
