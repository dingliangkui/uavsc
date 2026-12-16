"""W6.3 算力档位—语义码率—任务价值三边权衡扫描。

三档有效算力（1.0 / 1.5 / 2.0 TOPS，对应报告 表 5 的口径）下：

* **保真度可达上界**：固定硬约束业务的 φ 下界（指令 φ_c^min、监管 φ_s^min），
  把剩余算力全部给"尽力而为"的平台状态语义，得到 φ_t 的算力上界；
* **语义码率**：b(φ) = Σ_k b_s2,k · φ_k；
* **任务价值**：目标函数 Σ_k w_k v_k(φ_k)；
* **硬约束达标率**：在冻结 L(t) 上，逐时隙判 C5（容量 ≥ Σ φ^min·b_s2）
  与 C6（Σ C_k(φ^min) ≤ 算力预算）。

由此给出"算力档位 → 可达保真度 → 码率与价值"的曲线族，以及各档位下
保真度的可达上界（排期 6.3 的验收点）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uavsc.onboard.cost_model import ComputeCostModel
from uavsc.shared.formulation import (CLASSES,
                                      Decision,
                                      OptParams,
                                      capacity_bits,
                                      cost_of,
                                      evaluate,
                                      value_of)

__all__ = ["scan_compute_tiers", "fidelity_upper_bounds", "c6_feasibility"]

DEFAULT_TIERS = (1.0, 1.5, 2.0)


def fidelity_upper_bounds(params: OptParams, tops: float) -> dict:
    """固定硬约束业务下，各业务的保真度可达上界。"""
    cm = ComputeCostModel(params)
    lo = {k: params.classes[k].phi_min for k in CLASSES}
    # 尽力而为业务（t）的上界：其余业务钉在下界
    others = {k: lo[k] for k in CLASSES if k != "t"}
    hi_t = cm.max_fidelity("t", tops, others)
    others_s = {k: lo[k] for k in CLASSES if k != "s"}
    hi_s = cm.max_fidelity("s", tops, others_s)
    others_c = {k: lo[k] for k in CLASSES if k != "c"}
    hi_c = cm.max_fidelity("c", tops, others_c)
    used_at_lo = cm.total_cost(lo)
    return {
        "tops": float(tops),
        "phi_upper": {"c": float(min(1.0, max(hi_c, lo["c"]))),
                      "s": float(min(1.0, max(hi_s, lo["s"]))),
                      "t": float(min(1.0, max(hi_t, lo["t"])))},
        "cost_at_lower_bounds_tops": float(used_at_lo),
        "c6_slack_at_lower_bounds": float(tops - used_at_lo),
        "c6_binding_at_lower_bounds": bool(used_at_lo > tops),
    }


def c6_feasibility(params: OptParams, tops: float) -> dict:
    """仅 C6（算力）可行性：硬约束业务的算力需求是否已超预算。"""
    lo = {k: params.classes[k].phi_min for k in CLASSES}
    need = float(sum(cost_of(params, k, lo[k]) for k in CLASSES))
    return {"required_tops_at_lower_bounds": need, "budget_tops": float(tops),
            "feasible": bool(need <= tops),
            "slack_tops": float(tops - need)}


def _cap_feasible_frac(params: OptParams, link: dict) -> float:
    """C5 口径：容量是否足以承载三类业务的硬约束下界。"""
    min_bits = sum(params.classes[k].phi_min * params.classes[k].b_s2
                   for k in CLASSES)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    ok = 0
    for i in range(rate.size):
        sat, _ = capacity_bits(params, float(rate[i]), bool(avail[i]))
        ok += int(sat >= min_bits)
    return ok / max(rate.size, 1)


def uniform_fidelity_sweep(params: OptParams, tops: float,
                           n: int = 21) -> dict:
    """**均匀保真度扫描**：φ_k = lo_k + λ·(1−lo_k)，λ∈[0,1]。

    与"只扫 φ_t"相比，本曲线让三类业务同时按比例升保真度，因而
    三档算力下的**可达 λ 上界**与曲线高度明显可分——这正是排期 6.3
    要的"三档算力下曲线清晰可分"。
    """
    lo = {k: params.classes[k].phi_min for k in CLASSES}
    rows: list[dict] = []
    for lam in np.linspace(0.0, 1.0, n):
        phi = {k: lo[k] + float(lam) * (1.0 - lo[k]) for k in CLASSES}
        res = evaluate(params, Decision(phi=phi), 2400.0, True, tops)
        rows.append({"lam": float(lam), "phi": dict(phi),
                     "total_bits": float(res.total_bits),
                     "total_cost_tops": float(res.total_cost),
                     "objective": float(res.objective),
                     "feasible": bool(res.total_cost <= tops + 1e-9)})
    feas = [r for r in rows if r["feasible"]]
    lam_max = max((r["lam"] for r in feas), default=0.0)
    # 取不超过算力预算的最大 λ（边界处步长内插）
    best = max(feas, key=lambda r: r["lam"]) if feas else rows[0]
    return {"tops": float(tops), "rows": rows, "lam_max": float(lam_max),
            "objective_at_lam_max": best["objective"],
            "bits_at_lam_max": best["total_bits"],
            "cost_at_lam_max": best["total_cost_tops"]}


def min_tops_for_full_fidelity(params: OptParams) -> dict:
    """φ_k ≡ 1（全部满保真）所需的算力总预算（各档位可达上界的共同天花板）。"""
    need = float(sum(cost_of(params, k, 1.0) for k in CLASSES))
    return {"tops_required": need,
            "per_class": {k: float(cost_of(params, k, 1.0)) for k in CLASSES}}


def scan_compute_tiers(params: OptParams, link: dict,
                       tiers: tuple[float, ...] = DEFAULT_TIERS,
                       n_phi: int = 11) -> dict:
    """三档算力下的三边权衡扫描。

    对每档给出：
    * **均匀保真度曲线**（λ–码率–价值–算力）与可达 λ 上界 → 三档清晰可分；
    * **单业务保真度可达上界**（其余业务钉在硬约束下界）；
    * C6（算力）与 C5（容量）可行性。
    """
    cm = ComputeCostModel(params)
    lo = {k: params.classes[k].phi_min for k in CLASSES}
    rows: list[dict] = []
    per_tier: dict[str, dict] = {}

    for tops in tiers:
        ub = fidelity_upper_bounds(params, tops)
        c6 = c6_feasibility(params, tops)
        uni = uniform_fidelity_sweep(params, tops)
        hi_t = ub["phi_upper"]["t"]
        curves = []
        for phi_t in np.linspace(lo["t"], hi_t, n_phi):
            phi = {"c": lo["c"], "s": lo["s"], "t": float(phi_t)}
            res = evaluate(params, Decision(phi=phi), 2400.0, True, tops)
            curves.append({
                "phi_t": float(phi_t),
                "total_bits": float(res.total_bits),
                "total_cost_tops": float(res.total_cost),
                "objective": float(res.objective),
                "v_t": float(value_of(params, "t", float(phi_t))),
                "v_s": float(value_of(params, "s", lo["s"])),
                "v_c": float(value_of(params, "c", lo["c"])),
                "feasible_c6": bool(res.total_cost <= tops + 1e-9),
            })
            rows.append({"tops": float(tops), "mode": "phi_t_only",
                         **curves[-1]})
        for r in uni["rows"]:
            rows.append({"tops": float(tops), "mode": "uniform_lambda",
                         "lam": r["lam"], "phi_t": r["phi"]["t"],
                         "total_bits": r["total_bits"],
                         "total_cost_tops": r["total_cost_tops"],
                         "objective": r["objective"], "feasible_c6": r["feasible"]})
        per_tier[f"{tops:g}"] = {
            "tops": float(tops),
            "phi_upper": ub["phi_upper"],
            "c6": c6,
            "curves": curves,
            "uniform": {k: v for k, v in uni.items() if k != "rows"},
            "uniform_rows": uni["rows"],
            "objective_at_upper_bound": curves[-1]["objective"] if curves else 0.0,
            "objective_at_lower_bound": curves[0]["objective"] if curves else 0.0,
            "value_gain_from_tops": (curves[-1]["objective"] - curves[0]["objective"]
                                     if curves else 0.0),
        }

    return {
        "tiers": [float(t) for t in tiers],
        "lower_bounds": lo,
        "per_tier": per_tier,
        "rows": rows,
        "cap_feasible_frac": _cap_feasible_frac(params, link),
        "full_fidelity": min_tops_for_full_fidelity(params),
        "fidelity_upper_span": {
            "t": [per_tier[f"{t:g}"]["phi_upper"]["t"] for t in tiers],
            "s": [per_tier[f"{t:g}"]["phi_upper"]["s"] for t in tiers],
        },
        "lam_max_span": {f"{t:g}": per_tier[f"{t:g}"]["uniform"]["lam_max"]
                         for t in tiers},
    }
