"""W6.2 链路状态敏感性：在冻结 L(t) 上施加可复现扰动。

扰动维度（对应排期 6.2：档位跳变更快、中断更频繁、中断更长）
----------------------------------------------------------
本模块**不重新抽样信道**，而是在**同一冻结 L(t) 的仰角/载噪比序列**上重算
档位与可用性——这样扰动的只是"链路动态"，几何与噪声底噪保持不变，
敏感性差异可完全归因于被扰动的机制，符合"在 W2 的 L(t) 上做扰动"的口径。

::

    D1 档位跳变更快  —— 迟滞强度 × hys_scale（<1 削弱迟滞 → 门限附近反复跳档）
    D2 中断更频繁    —— 切换周期 × period_scale（<1 → 单位时间切换次数更多）
    D3 中断更长      —— 中断时长 × duration_scale（>1 → 单次中断占空比更高）
    D4 叠加          —— 上述三者同时施加（用于 6.5 压测）

复现性
------
所有扰动都同时由 (a) 冻结数组、(b) 显式参数、(c) 固定随机种子 决定，
故给定种子逐点可复现；中断时长仍从 :class:`HandoverProcess` 的固定池中截取，
保证同一扰动量下不同时长窗口互为前缀。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from uavsc.channel.handover import HandoverConfig, HandoverProcess
from uavsc.channel.link import link_availability
from uavsc.channel.rate import RateConfig, count_switches, select_rate, \
    tier_occupancy


@dataclass(frozen=True)
class PerturbSpec:
    """一次链路扰动的完整定义。"""

    name: str
    hysteresis_scale: float = 1.0        # <1 → 迟滞变弱 → 档位跳变更快
    outage_period_scale: float = 1.0     # <1 → 中断更频繁
    outage_duration_scale: float = 1.0   # >1 → 中断更长
    cn0_offset_db: float = 0.0           # <0 → 信道持续恶化（6.5 用）
    pin_tier_bps: float | None = None    # 固定档位（6.5：长时驻留最低档）
    note: str = ""

    @property
    def is_baseline(self) -> bool:
        return (self.hysteresis_scale == 1.0 and self.outage_period_scale == 1.0
                and self.outage_duration_scale == 1.0 and self.cn0_offset_db == 0.0
                and self.pin_tier_bps is None)


def _scaled_handover(base: HandoverConfig,
                     spec: PerturbSpec) -> HandoverConfig:
    """按扰动规格缩放切换参数（周期与中断时长）。"""
    return replace(
        base,
        period_s=max(base.period_s * spec.outage_period_scale, 0.2),
        outage_ms_min=max(base.outage_ms_min * spec.outage_duration_scale, 1e-3),
        outage_ms_max=max(base.outage_ms_max * spec.outage_duration_scale, 1e-3),
    )


def perturb_link(link: dict, spec: PerturbSpec,
                 rate_cfg: RateConfig | None = None,
                 ho_cfg: HandoverConfig | None = None,
                 seed: int | None = None) -> dict:
    """在冻结 L(t) 上施加一次扰动，返回新的链路状态字典。

    Parameters
    ----------
    link:
        ``LinkStateProcess.load()`` 返回的字典（须含 ``t_s``/``el_deg``/
        ``cn0_db_hz``/``available``/``rate_bps``）。
    spec:
        扰动规格；``PerturbSpec("baseline")`` 为恒等（用于对照）。
    rate_cfg, ho_cfg:
        基线配置（默认取模块内置默认值；W6 脚本传 ``params/constellation.yaml``
        加载的真实配置，保证与冻结件同源）。
    seed:
        中断随机性的种子（默认沿用 ``link["meta"]["seed"]``）。
    """
    rate_cfg = rate_cfg or RateConfig()
    ho_cfg = ho_cfg or HandoverConfig()
    if seed is None:
        seed = int(link.get("meta", {}).get("seed", 20261012))

    t = np.asarray(link["t_s"], dtype=np.float64)
    el = np.asarray(link["el_deg"], dtype=np.float64)
    cn0 = np.asarray(link["cn0_db_hz"], dtype=np.float64)
    cn0 = cn0 + spec.cn0_offset_db          # 信道持续恶化（6.5）

    # ① 档位：削弱/保持迟滞后重算（或按 pin_tier 固定）
    if spec.pin_tier_bps is not None:
        rate = np.full(t.size, float(spec.pin_tier_bps), dtype=np.float64)
    else:
        rc = replace(rate_cfg,
                     hysteresis_db=rate_cfg.hysteresis_db * spec.hysteresis_scale,
                     hysteresis_deg=(rate_cfg.hysteresis_deg
                                     * spec.hysteresis_scale))
        rate = select_rate(el, cn0, rc, hysteresis=True)

    # ② 中断：切换参数未变时**直接沿用冻结掩码**（保证 baseline 恒等），
    #    否则按缩放后的切换参数重算（种子固定 → 可复现）
    if (spec.outage_period_scale == 1.0 and spec.outage_duration_scale == 1.0
            and "outage" in link):
        outage = np.asarray(link["outage"], dtype=bool).copy()
    else:
        ho = HandoverProcess(_scaled_handover(ho_cfg, spec), seed=seed)
        outage = ho.outage_mask(t, float(t[-1]) if t.size else 0.0)

    # ③ 可用性与档位归零（与 state.sample() 同口径：**只**在中断期置零）
    #    注意：不按 available 再掩码 rate——冻结件在迟滞带内会保持档位，
    #    而容量计算始终由 available 决定（a=0 → cap=0），故此处保持一致
    #    才能让 baseline 与冻结件逐点相同。
    cn0_min = float(rate_cfg.cn0_thresholds_db_hz[0])
    el_min = float(rate_cfg.el_thresholds_deg[0])
    available = link_availability(el, cn0, outage, el_min, cn0_min)
    rate = np.where(outage, 0.0, rate)

    out = dict(link)
    out["cn0_db_hz"] = cn0
    out["outage"] = outage
    out["available"] = available
    out["rate_bps"] = rate
    out["meta"] = dict(link.get("meta", {}))
    out["meta"]["perturb"] = {
        "name": spec.name, "hysteresis_scale": spec.hysteresis_scale,
        "outage_period_scale": spec.outage_period_scale,
        "outage_duration_scale": spec.outage_duration_scale,
        "cn0_offset_db": spec.cn0_offset_db,
        "pin_tier_bps": spec.pin_tier_bps, "note": spec.note,
    }
    return out


def link_metrics(link: dict, rate_cfg: RateConfig | None = None
                 ) -> dict:
    """链路层面的扰动后特征（供敏感性曲线取横轴/纵轴）。"""
    rate_cfg = rate_cfg or RateConfig()
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    outage = np.asarray(link["outage"], dtype=bool)
    dt = float(t[1] - t[0]) if t.size > 1 else 0.02
    dur = float(t[-1] - t[0]) if t.size else 0.0

    # 中断窗口数（连续 True 段的个数）
    n_outage = 0
    prev = False
    for x in outage:
        if x and not prev:
            n_outage += 1
        prev = bool(x)

    occ = {f"{int(r['tier_bps'])}": round(r["fraction"], 4)
           for r in tier_occupancy(rate, rate_cfg, dt)}
    return {
        "duration_s": dur,
        "available_frac": float(np.mean(avail)) if avail.size else 0.0,
        "outage_frac": float(np.mean(outage)) if outage.size else 0.0,
        "n_outage": int(n_outage),
        "outage_per_min": n_outage / max(dur / 60.0, 1e-9),
        "n_switch": int(count_switches(rate)),
        "switch_per_min": count_switches(rate) / max(dur / 60.0, 1e-9),
        "mean_rate_bps": float(rate[rate > 0].mean()) if (rate > 0).any() else 0.0,
        "tier_occupancy": occ,
    }


def perturb_family(level: int = 3) -> list[PerturbSpec]:
    """构造敏感性分析的扰动族（含基线；强度由弱到强，共 1 + 3×level 档）。

    ``level`` 为每类扰动的档数（排期要求 ≥3）。
    """
    specs = [PerturbSpec("baseline", note="冻结 L(t) 原样（对照）")]
    for i in range(1, level + 1):
        k = i / level          # 0<k≤1 归一化强度
        specs.append(PerturbSpec(
            f"D1 档位跳变更快·{i}",
            hysteresis_scale=round(1.0 - 0.9 * k, 4),
            note="迟滞削弱 → 门限附近抖档加剧"))
    for i in range(1, level + 1):
        k = i / level
        specs.append(PerturbSpec(
            f"D2 中断更频繁·{i}",
            outage_period_scale=round(1.0 - 0.75 * k, 4),
            note="切换周期缩短 → 单位时间中断次数上升"))
    for i in range(1, level + 1):
        k = i / level
        specs.append(PerturbSpec(
            f"D3 中断更长·{i}",
            outage_duration_scale=round(1.0 + 2.0 * k, 4),
            note="单次中断时长放大 → 中断占空比上升"))
    return specs
