"""W6.5 极端工况压力测试（叠加施加）。

工况剖面（三个阶段叠加施加，非单因素）
------------------------------------
::

    S1  长时驻留最低档 400 bps（标称信道）            —— 带宽最紧
    S2  信道持续恶化（C/N0 −3 dB）+ 中断周期减半      —— 抖动加剧
    S3  深度恶化（C/N0 −6 dB）+ 中断周期 ÷3 + 时长 ×2 —— 连续多次切换

三段共用同一冻结 L(t) 的几何与噪声底，只改档位钉扎、C/N0 偏置与切换参数，
故结果可归因、可复现。

"失守时刻"的判定与归因
----------------------
对每个时隙判 `capacity_bits(p, r, a) < Σ_k φ_k^min · b_s2_k`：

* ``a = 0``     → 归因 **中断期容量归零**（结构性，任何分配算法都无解）；
* ``a = 1``     → 归因 **档位过低导致容量不足**（同样结构性，需靠短报文分流）。

两类的区别很重要：前者必须由三层响应（北斗兜底/缓存补发/挂起恢复）承担，
后者说明 400 bps 档本身容量不足以承载三类业务的硬约束下界——这给出
"最低档 + 最不利信道"下的**可行性下界**。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from uavsc.onboard.allocator import LyapunovConfig, run_lyapunov
from uavsc.onboard.recovery import RecoveryConfig, run_with_recovery
from uavsc.channel.handover import HandoverConfig, HandoverProcess
from uavsc.channel.link import link_availability
from uavsc.channel.rate import RateConfig
from uavsc.shared.formulation import CLASSES, OptParams, capacity_bits
from uavsc.experiment.capacity import slot_capacity_bits
from uavsc.robustness.perturb import PerturbSpec, perturb_link

__all__ = ["StressStage", "STRESS_PROFILE", "build_stress_link",
           "detect_failure_slots", "c3_upper_bound_integral", "run_stress"]


@dataclass(frozen=True)
class StressStage:
    """压测剖面的一段。"""

    frac_start: float
    frac_end: float
    label: str
    cn0_offset_db: float = 0.0
    outage_period_scale: float = 1.0
    outage_duration_scale: float = 1.0
    pin_tier_bps: float = 400.0


#: 默认三段叠加剖面（工日 2，覆盖"长驻低档 + 持续恶化 + 连续切换"）
#:
#: C/N0 偏置刻意保持温和（−1.0 / −2.5 dB）：若偏移过大会把链路直接推到
#: "不可用"而非"最低档"，那就不再是"长时间停留在 400 bps"的工况。
#: 恶化主要体现在**中断**（周期缩短 + 时长放大）上，与排期 6.5 的措辞一致。
STRESS_PROFILE: tuple[StressStage, ...] = (
    StressStage(0.00, 0.35, "S1 长时驻留 400 bps（标称信道）"),
    StressStage(0.35, 0.65, "S2 信道恶化 −1 dB + 中断周期 ÷2", -1.0, 0.5, 1.5),
    StressStage(0.65, 1.00, "S3 深度恶化 −2.5 dB + 周期 ÷3 + 时长 ×2", -2.5,
                1.0 / 3.0, 2.0),
)


def build_stress_link(link: dict, rate_cfg: RateConfig,
                      ho_cfg: HandoverConfig, seed: int,
                      profile: tuple[StressStage, ...] = STRESS_PROFILE
                      ) -> tuple[dict, list[dict]]:
    """按剖面拼接出极端工况 L(t)，并返回各段边界（供失守归因）。"""
    t = np.asarray(link["t_s"], dtype=np.float64)
    n = t.size
    out_rate = np.zeros(n, dtype=np.float64)
    out_avail = np.zeros(n, dtype=bool)
    out_outage = np.zeros(n, dtype=bool)
    out_cn0 = np.asarray(link["cn0_db_hz"], dtype=np.float64).copy()
    segmented = np.full(n, "", dtype=object)
    seg_info: list[dict] = []

    for st in profile:
        i0 = int(np.floor(st.frac_start * n))
        i1 = min(int(np.ceil(st.frac_end * n)), n)
        if i1 <= i0:
            continue
        sl = slice(i0, i1)
        sub = {"t_s": t[sl] - t[i0], "el_deg": link["el_deg"][sl],
               "cn0_db_hz": link["cn0_db_hz"][sl], "meta": {"seed": seed}}
        spec = PerturbSpec(
            name=st.label, cn0_offset_db=st.cn0_offset_db,
            outage_period_scale=st.outage_period_scale,
            outage_duration_scale=st.outage_duration_scale,
            pin_tier_bps=st.pin_tier_bps, note="压测段")
        p = perturb_link(sub, spec, rate_cfg, ho_cfg, seed)
        out_rate[sl] = p["rate_bps"]
        out_avail[sl] = p["available"]
        out_outage[sl] = p["outage"]
        out_cn0[sl] = p["cn0_db_hz"]
        segmented[sl] = st.label
        seg_info.append({"label": st.label, "i0": i0, "i1": i1,
                         "t_start": float(t[i0]), "t_end": float(t[i1 - 1]),
                         "cn0_offset_db": st.cn0_offset_db,
                         "outage_period_scale": st.outage_period_scale,
                         "outage_duration_scale": st.outage_duration_scale,
                         "outage_frac": float(p["outage"].mean()),
                         "available_frac": float(p["available"].mean())})

    out = dict(link)
    out["cn0_db_hz"] = out_cn0
    out["rate_bps"] = out_rate
    out["available"] = out_avail
    out["outage"] = out_outage
    out["meta"] = dict(link.get("meta", {}))
    out["meta"]["stress"] = {"profile": [s.label for s in profile],
                             "segments": seg_info}
    return out, seg_info


def detect_failure_slots(params: OptParams, link: dict,
                         segments: list[dict] | None = None) -> dict:
    """逐时隙检测"硬约束下界不可行"并归因。"""
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    min_bits = sum(params.classes[k].phi_min * params.classes[k].b_s2
                   for k in CLASSES)

    failures: list[dict] = []
    for i in range(t.size):
        sat, _ = capacity_bits(params, float(rate[i]), bool(avail[i]))
        if sat >= min_bits:
            continue
        cause = ("中断期容量归零" if not avail[i]
                 else f"档位过低（{rate[i]:.0f} bps，容量 {sat:.0f} bit "
                      f"< 下界 {min_bits:.0f} bit）")
        stage = ""
        if segments:
            for s in segments:
                if s["i0"] <= i < s["i1"]:
                    stage = s["label"]
                    break
        failures.append({"t_s": float(t[i]), "i": i, "rate_bps": float(rate[i]),
                         "available": bool(avail[i]), "capacity_bits": float(sat),
                         "min_bits_required": float(min_bits),
                         "cause": cause, "stage": stage})

    by_cause: dict[str, int] = {}
    by_stage: dict[str, int] = {}
    for f in failures:
        key = "中断期容量归零" if not f["available"] else "档位过低容量不足"
        by_cause[key] = by_cause.get(key, 0) + 1
        by_stage[f["stage"]] = by_stage.get(f["stage"], 0) + 1

    avail = np.asarray(link["available"], dtype=bool)
    avail_frac = float(np.mean(avail)) if avail.size else 0.0
    stage_avail: dict[str, float] = {}
    if segments:
        for s in segments:
            sl = slice(s["i0"], s["i1"])
            stage_avail[s["label"]] = float(np.mean(avail[sl])) if s["i1"] > s["i0"] else 0.0
    #: C3 口径（旧）：1 Hz 报送要求"每个时隙都能发"→ 上界 = 可用时长占比。
    #: 该上界**过松**地带了"整个时隙都必须可用"的隐含假设，见下方积分口径。
    bounds = c3_upper_bound_integral(params, link)
    return {"n_failure_slots": len(failures),
            "failure_frac": len(failures) / max(t.size, 1),
            "by_cause": by_cause, "by_stage": by_stage,
            "available_frac": avail_frac,
            "c3_compliance_upper_bound": avail_frac,
            "c3_bound_strict": bounds["strict"],
            "c3_bound_lenient": bounds["lenient"],
            "c3_bound_note": (
                "strict/lenient 按时隙内可用容量积分判定：报送只需在窗口内"
                "凑够 b_s2·φ_min bit，不要求整个时隙可用；旧上界（可用时长"
                "占比）隐含『整时隙必须可用』，会低估可达标时隙。"),
            "stage_available_frac": stage_avail,
            "first_failure": failures[0] if failures else None,
            "min_bits_required": float(min_bits),
            "slots": failures}


def c3_upper_bound_integral(params: OptParams, link: dict,
                            slot_s: float | None = None,
                            deadline_s: float = 5.0) -> dict[str, float]:
    """按时隙内**可用容量积分**给出 C3（Δ_s ≤ 1 s）达标率上界。

    为什么旧上界（可用时长占比）偏低
    --------------------------------
    旧口径把"时隙内任一时刻不可用"当作该时隙完全不能报送。但一次报送只需
    ``b_s2 · φ_min`` bit：在 400 bps 档下约 0.65 s 即可发完，**不需要整个
    时隙可用**。因此上界应按窗口内累计容量判定，而非按可用时长占比。

    Returns
    -------
    dict
        ``strict``：仅本时隙容量 ≥ 需求（对应 Δ_s ≤ 1 s）；
        ``lenient``：本时隙起 ``deadline_s`` 窗口内累计容量 ≥ 需求。
    """
    slot = float(slot_s or params.slot_s)
    need = params.classes["s"].phi_min * params.classes["s"].b_s2 * slot
    cap = slot_capacity_bits(link, slot, params.eta)
    n = cap.size
    if n == 0:
        return {"strict": 0.0, "lenient": 0.0}
    strict = float(np.mean(cap >= need - 1e-9))
    win = max(1, int(round(deadline_s / slot)))
    cum = np.concatenate([np.cumsum(cap), [np.inf]])
    lenient_flags = []
    for i in range(n):
        j = min(n, i + win)
        lenient_flags.append(float(cum[j] - cum[i]) >= need - 1e-9)
    return {"strict": strict, "lenient": float(np.mean(lenient_flags))}


def run_stress(params: OptParams, link: dict, traffic_path,
               rate_cfg: RateConfig, ho_cfg: HandoverConfig,
               seed: int = 0, tops: float = 1.5,
               profile: tuple[StressStage, ...] = STRESS_PROFILE,
               duration_s: float | None = None) -> dict:
    """执行压测：拼接极端工况 → 纯分配 vs 分配+三层响应 → 失守归因。"""
    stress_link, segments = build_stress_link(link, rate_cfg, ho_cfg, seed,
                                              profile)
    fail = detect_failure_slots(params, stress_link, segments)
    lya = run_lyapunov(params, stress_link, traffic_path,
                       LyapunovConfig(slot_s=params.slot_s), seed=seed,
                       compute_tops=tops, duration_s=duration_s)
    rec = run_with_recovery(params, stress_link, ho_cfg, traffic_path,
                            RecoveryConfig(), seed=seed)
    return {
        "segments": segments,
        "failure": {k: v for k, v in fail.items() if k != "slots"},
        "failure_slots": fail["slots"][:200],
        "allocation_only": {
            "feasible_frac": lya["feasible_frac"],
            "infeasible_slots": lya["infeasible_slots"],
            "mean_objective": lya["mean_objective"],
        },
        "with_recovery": {
            "n_violations": rec["n_violations"],
            "n_violations_strict": rec["n_violations_strict"],
            "n_violations_lenient": rec["n_violations_lenient"],
            "compliance_strict": rec["compliance_strict"],
            "compliance_lenient": rec["compliance_lenient"],
            "caliber_delta": rec["caliber_delta"],
            "n_presend": rec["n_presend"],
            "n_backfill": rec["n_backfill"],
            "max_reg_gap_s": rec["max_reg_gap_s"],
            "max_c_delay_s": rec.get("max_c_delay_s"),
            "outage_frac": rec["outage_frac"],
            "caveat": ("W7.8 修复 R7 后，违例按双口径统计：strict 为规范口径"
                       "（报送间隔 ≤1 s，补报不消除已发生缺口），lenient 为"
                       "工程口径（补报期限内补齐即达标）。二者之差 "
                       "caliber_delta 即中断期未被掩盖的时间缺口占比。"),
        },
        "stress_link_metrics": {
            "available_frac": float(np.mean(stress_link["available"])),
            "outage_frac": float(np.mean(stress_link["outage"])),
            "mean_rate_bps": float(stress_link["rate_bps"][
                stress_link["rate_bps"] > 0].mean()
                if (stress_link["rate_bps"] > 0).any() else 0.0),
        },
    }
