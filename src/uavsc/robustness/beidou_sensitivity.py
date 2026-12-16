"""W6.4 北斗短报文四参数敏感性。

四参数（对应排期 6.4）
--------------------
1. **帧长** ``frame_bits`` ∈ {560（全球）, 14000（区域）} bit
2. **准入频次** ``max_frames_per_min``（帧/min）
3. **时延** ``latency_s``（报文端到端时延）
4. **弱确认** ``ack_success_prob``（回执成功率）

度量口径（三类）
----------------
``A. 帧内语义充分性``
    一帧是否足以承载一个报送周期内的语义码量：
    ``frame_bits ≥ required_bps · report_period_s``。

``B. 中断期兜底覆盖率``
    对一个时长 D 的中断窗口，准入频次允许发出的帧数 ``n = f·D/60``，
    其可承载净荷 ``n·frame_bits`` 与"该窗口内的上链语义欠账
    ``required_bps·D``"之比，截断到 1。

``C. 补报时延可行性``
    弱确认下期望投递时延 ``L_eff = latency_s / ack_success_prob``；
    须落在补报期限 ``T_rec^max`` 之内，否则该通道连兜底都做不到。

"兜底而非主通道"的适用边界
--------------------------
* 主通道替代性：1 Hz 报送需 ``f ≥ 60`` 帧/min，而典型准入 ≤1 帧/min
  → **存在 60/f 倍缺口**，通道在频次上不可能取代主通道；
* 兜底可行性：只要 ``frame_bits ≥ required_bps·D``（D 为典型中断时长）且
  ``L_eff ≤ T_rec^max``，通道即可承担**中断期应急报送**；
* 时延边界：``latency_s`` 超过 ``T_rec^max`` 时，即使频次与帧长都满足，
  兜底也失效——这给出该通道的**适用天花板**。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from uavsc.channel.handover import HandoverConfig, HandoverProcess

__all__ = ["BeidouSensitivity", "scan_frame_bits", "scan_admission",
           "scan_latency", "scan_ack", "four_parameter_scan",
           "applicability_boundary"]

#: W1 实测 S2 语义码率（bps），作为"被承载语义"的基准需求
S2_REQUIRED_BPS = 584.1


@dataclass(frozen=True)
class BeidouSensitivity:
    """四参数敏感性分析器。"""

    required_bps: float = S2_REQUIRED_BPS
    report_period_s: float = 1.0
    t_rec_max_s: float = 5.0          # 失联检测与恢复时间上限（C4）
    frame_bits_global: int = 560
    frame_bits_region: int = 14000
    base_frames_per_min: float = 1.0
    base_latency_s: float = 3.0
    base_ack: float = 0.85

    # ---- 三类度量 -------------------------------------------------------
    def frame_sufficiency(self, frame_bits: int) -> dict:
        need = self.required_bps * self.report_period_s
        return {"required_bits": need, "frame_bits": frame_bits,
                "adequate": bool(frame_bits >= need),
                "margin_bits": float(frame_bits - need),
                "carried_seconds": float(frame_bits / self.required_bps)}

    def outage_coverage(self, frame_bits: int, frames_per_min: float,
                        outage_s: float) -> dict:
        """中断期兜底覆盖率（区分"连续配额"与"整数帧"两种口径）。"""
        n = frames_per_min * outage_s / 60.0        # 连续配额（平均可发帧数）
        n_int = int(n)                              # 帧的原子性 → 必须取整
        need = self.required_bps * outage_s
        cap = n * frame_bits
        return {"n_frames": n, "n_frames_integer": n_int,
                "payload_bits": cap, "need_bits": need,
                "coverage": float(min(1.0, cap / need)) if need > 0 else 1.0,
                "coverage_discrete": (float(min(1.0, n_int * frame_bits / need))
                                      if need > 0 else 1.0),
                "can_send_in_window": bool(n_int >= 1)}

    def backfill_rate_balance(self, frame_bits: int, frames_per_min: float,
                              outage_per_min: float) -> dict:
        """**补报速率平衡**：短报文的持续承载速率 vs 中断欠账的产生速率。

        = 帧率 × 帧长  与  中断频率 × 单次欠账（``required_bps·D``） 之比。
        这是判断"能否用短报文持续补报中断欠账"的关键量（比单次覆盖更本质）。
        """
        cap_bps = frames_per_min / 60.0 * frame_bits          # bit/s
        need_bps = outage_per_min / 60.0 * self.required_bps  # bit/s
        return {"capacity_bps": float(cap_bps), "required_bps": float(need_bps),
                "coverage": float(min(1.0, cap_bps / need_bps))
                if need_bps > 0 else 1.0,
                "shortfall_x": float(need_bps / cap_bps)
                if cap_bps > 0 else float("inf")}

    def backfill_feasible(self, latency_s: float, ack: float) -> dict:
        l_eff = latency_s / max(ack, 1e-9)
        return {"latency_eff_s": l_eff, "t_rec_max_s": self.t_rec_max_s,
                "feasible": bool(l_eff <= self.t_rec_max_s),
                "slack_s": float(self.t_rec_max_s - l_eff)}

    def main_channel_gap(self, frames_per_min: float) -> dict:
        need = 60.0 / self.report_period_s
        return {"frames_needed_per_min": need,
                "frames_available_per_min": frames_per_min,
                "shortfall_x": float(need / max(frames_per_min, 1e-9))}

    # ---- 参考中断窗口 ---------------------------------------------------
    @staticmethod
    def outage_stats(link: dict, ho_cfg: HandoverConfig | None = None,
                     seed: int | None = None) -> dict:
        """从 L(t)（或按配置重建）统计中断窗口：均值/最大时长、占空比。"""
        o = np.asarray(link["outage"], dtype=bool)
        t = np.asarray(link["t_s"], dtype=np.float64)
        dt = float(t[1] - t[0]) if t.size > 1 else 0.02
        runs, cur = [], 0
        for x in o:
            if x:
                cur += 1
            elif cur:
                runs.append(cur * dt)
                cur = 0
        if cur:
            runs.append(cur * dt)
        run = np.array(runs, dtype=np.float64) if runs else np.zeros(1)
        dur = float(t[-1] - t[0]) if t.size else 0.0
        return {"n_outage": int(run.size),
                "outage_mean_s": float(run.mean()),
                "outage_max_s": float(run.max()),
                "duty_cycle": float(np.mean(o)) if o.size else 0.0,
                "outage_per_min": (run.size / (dur / 60.0)
                                   if dur > 0 else 0.0),
                "duration_s": dur}


# --------------------------------------------------------------------------
# 单参数扫描
# --------------------------------------------------------------------------
def scan_frame_bits(s: BeidouSensitivity, outage_s: float,
                    outage_per_min: float = 4.0) -> list[dict]:
    rows = []
    for bits, label in ((s.frame_bits_global, "全球 560 bit"),
                        (s.frame_bits_region, "区域 14000 bit")):
        fs = s.frame_sufficiency(bits)
        cov = s.outage_coverage(bits, s.base_frames_per_min, outage_s)
        bal = s.backfill_rate_balance(bits, s.base_frames_per_min,
                                      outage_per_min)
        rows.append({"参数": "帧长", "取值": label, "frame_bits": bits,
                     "adequate": fs["adequate"],
                     "carried_seconds": fs["carried_seconds"],
                     "outage_coverage": cov["coverage"],
                     "can_send_in_window": cov["can_send_in_window"],
                     "backfill_rate_coverage": bal["coverage"],
                     "backfill_shortfall_x": bal["shortfall_x"]})
    return rows


def scan_admission(s: BeidouSensitivity, outage_s: float,
                   values=(0.25, 0.5, 1.0, 2.0, 6.0, 60.0),
                   outage_per_min: float = 4.0) -> list[dict]:
    rows = []
    for f in values:
        cov = s.outage_coverage(s.frame_bits_global, f, outage_s)
        bal = s.backfill_rate_balance(s.frame_bits_global, f, outage_per_min)
        gap = s.main_channel_gap(f)
        rows.append({"参数": "准入频次", "取值": f"{f:g} 帧/min",
                     "frames_per_min": f,
                     "outage_coverage": cov["coverage"],
                     "can_send_in_window": cov["can_send_in_window"],
                     "backfill_rate_coverage": bal["coverage"],
                     "main_channel_shortfall_x": gap["shortfall_x"],
                     "can_be_main_channel": bool(f >= 60.0)})
    return rows


def scan_latency(s: BeidouSensitivity, values=(0.5, 1.0, 3.0, 5.0, 10.0, 30.0),
                 ack: float | None = None) -> list[dict]:
    ack = s.base_ack if ack is None else ack
    rows = []
    for L in values:
        bf = s.backfill_feasible(L, ack)
        rows.append({"参数": "时延", "取值": f"{L:g} s", "latency_s": L,
                     **bf})
    return rows


def scan_ack(s: BeidouSensitivity, values=(0.5, 0.7, 0.85, 0.95, 1.0),
             latency_s: float | None = None) -> list[dict]:
    L = s.base_latency_s if latency_s is None else latency_s
    rows = []
    for p in values:
        bf = s.backfill_feasible(L, p)
        rows.append({"参数": "弱确认回执率", "取值": f"{p:g}",
                     "ack_success_prob": p, **bf})
    return rows


# --------------------------------------------------------------------------
def four_parameter_scan(link: dict, s: BeidouSensitivity | None = None
                        ) -> dict:
    """四参数完整扫描 + 兜底定位边界判定。"""
    s = s or BeidouSensitivity()
    st = s.outage_stats(link)
    D = st["outage_mean_s"] or 0.262        # 典型中断时长（缺省取 262 ms）
    opm = st.get("outage_per_min") or (60.0 * st["duty_cycle"] / max(D, 1e-9))
    return {
        "outage_stats": st,
        "reference_outage_s": D,
        "outage_per_min": opm,
        "frame_bits": scan_frame_bits(s, D, opm),
        "admission": scan_admission(s, D, outage_per_min=opm),
        "latency": scan_latency(s),
        "ack": scan_ack(s),
        "boundary": applicability_boundary(s, D, st, opm),
    }


def applicability_boundary(s: BeidouSensitivity, outage_s: float,
                           outage_stats: dict | None = None,
                           outage_per_min: float = 4.0) -> dict:
    """给出该通道"兜底/应急通道而非主通道"的定量适用边界。"""
    gap = s.main_channel_gap(s.base_frames_per_min)
    cov_g = s.outage_coverage(s.frame_bits_global, s.base_frames_per_min,
                              outage_s)
    cov_r = s.outage_coverage(s.frame_bits_region, s.base_frames_per_min,
                              outage_s)
    bal_g = s.backfill_rate_balance(s.frame_bits_global, s.base_frames_per_min,
                                    outage_per_min)
    bal_r = s.backfill_rate_balance(s.frame_bits_region, s.base_frames_per_min,
                                    outage_per_min)
    bf = s.backfill_feasible(s.base_latency_s, s.base_ack)

    # 边界一：使补报速率平衡恰好覆盖所需的最低帧率
    need_bps = outage_per_min / 60.0 * s.required_bps
    f_min_global = need_bps * 60.0 / s.frame_bits_global
    # 边界二：时延天花板与回执率地板
    latency_ceiling = s.t_rec_max_s * s.base_ack
    ack_floor = s.base_latency_s / s.t_rec_max_s

    return {
        "as_main_channel": {
            "feasible": bool(s.base_frames_per_min >= 60.0),
            "shortfall_x": gap["shortfall_x"],
            "reason": (f"1 Hz 报送需 {gap['frames_needed_per_min']:g} 帧/min，"
                       f"典型准入 {s.base_frames_per_min:g} 帧/min，"
                       f"缺口 {gap['shortfall_x']:.0f}× → 频次上不可替代主通道"),
        },
        "as_outage_backup": {
            "feasible": bool(bal_r["coverage"] >= 1.0 and bf["feasible"]),
            "global_frame": {
                "can_send_in_window": cov_g["can_send_in_window"],
                "coverage": cov_g["coverage"],
                "backfill_rate_coverage": bal_g["coverage"],
            },
            "region_frame": {
                "can_send_in_window": cov_r["can_send_in_window"],
                "coverage": cov_r["coverage"],
                "backfill_rate_coverage": bal_r["coverage"],
            },
            "backfill_feasible": bf["feasible"],
            "reason": (
                "单次中断窗口内无法整帧发出（配额 "
                f"{cov_g['n_frames']:.4f} 帧 < 1），故兜底形态只能是"
                "「中断期缓存 + 恢复后经短报文补发」；区域帧（14000 bit）"
                f"的补报速率覆盖 {bal_r['coverage']:.1%}，可支撑；"
                f"全球帧（560 bit）仅 {bal_g['coverage']:.1%}，"
                f"缺口 {bal_g['shortfall_x']:.2f}×，不足以覆盖全部中断欠账"),
        },
        "latency_ceiling_s": float(latency_ceiling),
        "ack_floor": float(ack_floor),
        "min_frames_per_min_global": float(f_min_global),
        "note": ("适用边界：① 频次上不可作主通道（缺口 60/f 倍）；"
                 "② 中断窗口内发不出整帧 → 兜底只能是低频补报，"
                 f"全球帧需 ≥{f_min_global:.1f} 帧/min 才够覆盖中断欠账（现为 "
                 f"{s.base_frames_per_min:g}），区域帧余量 "
                 f"{bal_r['coverage']:.1f}×；"
                 f"③ 时延须 ≤ {latency_ceiling:.2f} s 且回执率 ≥ {ack_floor:.2f}，"
                 "否则连兜底亦失效。"),
    }
