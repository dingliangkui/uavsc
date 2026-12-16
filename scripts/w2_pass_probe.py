"""W2 单星过境时序探针 —— 把"一次过境"拆成可写进论文的网络时序量。

回答六个问题，每个都给出可复现的数值与统计口径::

    ① 单星连续可服务多久？        → pass_duration_s（仰角 ≥ el_min 的时长）
    ② 一次过境切换几次波束？      → n_switch = ⌈(T − φ·D/v_g)/(D/v_g)⌉
    ③ 每次切换中断多久？          → 139–384 ms（文献 [25] 区间，种子可复现）
    ④ 仰角变化会导致调档吗？      → 档位台阶表（每级档位的进入仰角与驻留）
    ⑤ 会不会没等掉档就换星？      → 最低档到达时刻 vs 过境结束时刻
    ⑥ 可行性速率下界是多少？      → 最低档 400 bps + 其 el/C-N0 门限

口径与边界（与 W2 冻结产物保持一致，勿另起一套）
------------------------------------------------
* **几何**：直接调用 :class:`~uavsc.traj.orbit.CircularOrbit`，取 24 h 内最长
  可见窗口，按 ``--dt`` 重采样后重算仰角与斜距，不做插值近似。
* **波束切换**：采用**沿轨等距栅格**——星下点每前进一个波束直径 D 发生一次
  重配，间隔恒为 ``D / v_g``。这与 :meth:`CircularOrbit.beam_dwell_time_s`
  和 W2 的 15 s 关联栅格同口径（D = 100 km → 15.1 s，偏差 0.7%）。
  已知近似：低仰角处波束在地面的投影被拉长（1/cos 效应），真实切换会比本
  模型**更稀**；故本模型给出切换次数的**上界**，不会低估中断总量。
* **中断时长**：沿用 :class:`~uavsc.channel.handover.HandoverConfig` 的
  139–384 ms。该区间实测自**星间切换**（文献 [25]）；星内波束重配没有公开
  实测值，这里按"保守取上界"处理，可用 ``--outage-ms-min/max`` 替换做敏感性。
* **档位**：调用 :func:`~uavsc.channel.rate.select_rate`（仰角 + C/N0 + 迟滞）。
  台阶时刻取首次越门限的采样点，时间分辨率即 ``--dt``。
* 输出只落在 ``result/pass_probe/``，**不触碰冻结的 L(t) 与 68 项哈希**。

用法::

    python scripts/w2_pass_probe.py                  # 100 km 波束，全量输出
    python scripts/w2_pass_probe.py --beam-km 50 --no-figure
    python scripts/w2_pass_probe.py --el-min 25      # 换星门限单点
    python scripts/w2_pass_probe.py --no-noise       # 关掉 C/N0 噪声，看几何台阶
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.channel.handover import HandoverConfig, HandoverProcess  # noqa: E402
from uavsc.channel.link import LinkConfig, cn0_db_hz  # noqa: E402
from uavsc.channel.rate import RateConfig, select_rate  # noqa: E402
from uavsc.channel.state import load_all_configs  # noqa: E402
from uavsc.traj.orbit import CircularOrbit, sample_times  # noqa: E402

PARAMS = ROOT / "params" / "constellation.yaml"
OUT_DIR = ROOT / "result" / "pass_probe"


@dataclass
class ProbeConfig:
    """探针参数（默认值即论文口径）。"""

    dt_s: float = 0.02              # 采样步长（与 W2 绘图一致）
    search_hours: float = 24.0      # 过境搜索时长
    coarse_dt_s: float = 1.0        # 粗扫步长（只用于找可见窗口）
    beam_km: float = 100.0          # 波束直径；100 km ↔ 15.1 s 关联栅格
    seed: int = 20261116
    noise: bool = True              # C/N0 测量噪声（关闭得到几何决定的干净台阶）
    phase_frac: float | None = None  # 首个切换相位（None = 按种子抽）
    outage_ms_min: float | None = None
    outage_ms_max: float | None = None


# --------------------------------------------------------------------------
# 几何
# --------------------------------------------------------------------------
def find_passes(orbit: CircularOrbit, el_min: float,
                cfg: ProbeConfig) -> list[tuple[float, float]]:
    """24 h 内所有可见窗口 ``[(t0, t1), ...]``（秒，绝对时刻）。"""
    t = sample_times(cfg.search_hours * 3600.0, cfg.coarse_dt_s)
    return orbit.service_windows(t, el_min)


def _cross(t: np.ndarray, el: np.ndarray, i: int, el_min: float) -> float:
    """在采样点 i 附近线性插值求 ``el = el_min`` 的时刻。"""
    if i <= 0 or i >= t.size - 1:
        return float(t[i])
    prev, cur = el[i - 1], el[i]
    if abs(cur - prev) < 1e-12:
        return float(t[i])
    frac = (el_min - prev) / (cur - prev)
    return float(t[i - 1] + frac * (t[i] - t[i - 1]))


def sample_pass(orbit: CircularOrbit, window: tuple[float, float],
                el_min: float, cfg: ProbeConfig) -> dict:
    """在可见窗口上按 ``dt`` 重采样。

    先用细网格在 ``[t0−2, t1+2]`` 内重新定位仰角穿越门限的时刻（插值到
    亚步长），再在 ``[t_start, t_end]`` 上等间隔取点重算几何量——窗口时长
    不依赖粗扫步长。
    """
    t0, t1 = window
    fine = np.arange(t0 - 2.0, t1 + 2.0, min(cfg.dt_s, 0.5))
    el_fine = orbit.elevation_deg(fine)
    mask = el_fine >= el_min
    if not mask.any():
        raise RuntimeError("窗口内无达标采样，几何参数或门限有误")
    i0 = int(np.argmax(mask))
    i1 = int(len(mask) - 1 - np.argmax(mask[::-1]))
    t_start = _cross(fine, el_fine, i0, el_min)
    t_end = _cross(fine, el_fine, i1, el_min)

    n = max(int(round((t_end - t_start) / cfg.dt_s)) + 1, 2)
    t_abs = np.linspace(t_start, t_end, n)
    # 端点向内让 1 ms：t_start 恰好落在 el = el_min 上，浮点误差会把首末点
    # 判成 9.9999° → 档位索引 −1 → 速率 0，凭空造出一个不可用段。
    t_abs[0] += 1e-3
    t_abs[-1] -= 1e-3
    return {
        "t_rel_s": t_abs - t_start,
        "el_deg": orbit.elevation_deg(t_abs),
        "range_km": orbit.slant_range_km(t_abs),
        "duration_s": float(t_end - t_start),
        "window_abs_s": (float(t_start), float(t_end)),
    }


# --------------------------------------------------------------------------
# 波束切换
# --------------------------------------------------------------------------
def beam_switch_events(duration_s: float, beam_km: float,
                       ground_speed_m_s: float, phase_frac: float) -> dict:
    """沿轨栅格下的切换时刻：``dwell = D / v_g``，首切在 ``φ·dwell``。"""
    dwell = beam_km * 1e3 / ground_speed_m_s
    if dwell <= 0:
        raise ValueError("波束直径与地面速度必须为正")
    first = max(phase_frac, 1e-9) * dwell
    times = np.arange(first, duration_s, dwell)
    return {"dwell_s": float(dwell), "times_s": times,
            "n": int(times.size), "first_s": float(first),
            "phase_frac": float(phase_frac)}


def draw_outages(n: int, ho_cfg: HandoverConfig, probe: ProbeConfig,
                 seed: int) -> np.ndarray:
    """为 n 次切换抽取中断时长（ms），复用 handover 模块的同一分布。"""
    cfg = HandoverConfig(
        period_s=ho_cfg.period_s,
        outage_ms_min=(probe.outage_ms_min if probe.outage_ms_min is not None
                       else ho_cfg.outage_ms_min),
        outage_ms_max=(probe.outage_ms_max if probe.outage_ms_max is not None
                       else ho_cfg.outage_ms_max),
        outage_dist=ho_cfg.outage_dist,
    )
    return HandoverProcess(cfg, seed=seed).draw_durations(n)


# --------------------------------------------------------------------------
# 档位
# --------------------------------------------------------------------------
def tier_segments(t_rel: np.ndarray, rate: np.ndarray, dt_s: float) -> list[dict]:
    """把档位序列切成常值段（首末段为不完整驻留）。"""
    if rate.size < 2:
        return []
    idx = np.where(np.diff(rate) != 0)[0] + 1
    starts = np.concatenate(([0], idx))
    ends = np.concatenate((idx, [rate.size]))
    segs = []
    for s, e in zip(starts, ends):
        segs.append({
            "t_start_s": float(t_rel[s]),
            "t_end_s": float(t_rel[min(e, rate.size - 1)]),
            "dur_s": float((e - s) * dt_s),
            "rate_bps": float(rate[s]),
        })
    return segs


def tier_transitions(segs: list[dict], el: np.ndarray,
                     t_rel: np.ndarray) -> list[dict]:
    """相邻段的档位变化（含发生时刻与当时仰角）。"""
    rows = []
    for a, b in zip(segs[:-1], segs[1:]):
        rows.append({
            "t_s": b["t_start_s"],
            "from_bps": a["rate_bps"],
            "to_bps": b["rate_bps"],
            "delta_bps": b["rate_bps"] - a["rate_bps"],
            "el_deg": float(np.interp(b["t_start_s"], t_rel, el)),
            "direction": "down" if b["rate_bps"] < a["rate_bps"] else "up",
        })
    return rows


def tier_summary(segs: list[dict], cfg: RateConfig,
                 duration_s: float) -> list[dict]:
    """逐档驻留统计：总时长、段数、单段均值/最短/最长。"""
    rows = []
    for tier in (*cfg.tiers_bps, 0.0):
        durs = [s["dur_s"] for s in segs if s["rate_bps"] == tier]
        rows.append({
            "tier_bps": float(tier),
            "total_s": float(sum(durs)),
            "fraction": float(sum(durs) / duration_s) if duration_s else 0.0,
            "n_segments": len(durs),
            "mean_s": float(np.mean(durs)) if durs else 0.0,
            "min_s": float(np.min(durs)) if durs else 0.0,
            "max_s": float(np.max(durs)) if durs else 0.0,
        })
    return rows


# --------------------------------------------------------------------------
# 单次探针
# --------------------------------------------------------------------------
def probe(orbit: CircularOrbit, link_cfg: LinkConfig, rate_cfg: RateConfig,
          ho_cfg: HandoverConfig, cfg: ProbeConfig, el_min: float, *,
          beam_km: float | None = None, noise: bool | None = None,
          passes: list[tuple[float, float]] | None = None,
          keep_series: bool = False) -> dict:
    """跑一次完整探针，返回可写入论文的全部数值。"""
    beam_km = cfg.beam_km if beam_km is None else float(beam_km)
    noise = cfg.noise if noise is None else bool(noise)
    el_min = float(el_min)

    wins = find_passes(orbit, el_min, cfg) if passes is None else passes
    if not wins:
        raise RuntimeError("24 h 内无可见窗口")
    window = max(wins, key=lambda w: w[1] - w[0])
    geo = sample_pass(orbit, window, el_min, cfg)
    t_rel, el, rng_km = geo["t_rel_s"], geo["el_deg"], geo["range_km"]
    dt, total = cfg.dt_s, geo["duration_s"]

    # ① 波束切换 + 中断
    phase = (cfg.phase_frac if cfg.phase_frac is not None
             else float(np.random.default_rng(cfg.seed).uniform(0.0, 1.0)))
    ev = beam_switch_events(total, beam_km, orbit.ground_track_speed_m_s, phase)
    durs_ms = draw_outages(ev["n"], ho_cfg, cfg, seed=cfg.seed + 1)
    outage = np.zeros(t_rel.size, dtype=bool)
    for t0, ms in zip(ev["times_s"], durs_ms):
        outage |= (t_rel >= t0) & (t_rel < t0 + ms * 1e-3)

    # ② C/N0 与档位
    rng_link = np.random.default_rng(cfg.seed + 2)
    cn0 = cn0_db_hz(rng_km, el, link_cfg,
                    rng=rng_link if noise else None,
                    noise_std_db=link_cfg.cn0_noise_std_db if noise else 0.0,
                    dt_s=dt)
    rate = select_rate(el, cn0, rate_cfg, hysteresis=True)
    segs = tier_segments(t_rel, rate, dt)
    trans = tier_transitions(segs, el, t_rel)
    tiers = tier_summary(segs, rate_cfg, total)

    # ③ 档位可达性：用无噪声 C/N0 判断"几何上能否上到该档"，
    #    升档门限 = cn0_threshold + hysteresis（与 select_rate 的升档规则一致）。
    cn0_ref = cn0_db_hz(rng_km, el, link_cfg, rng=None, noise_std_db=0.0)
    peak = float(cn0_ref.max())
    reach = []
    for tier, thr in zip(rate_cfg.tiers_bps, rate_cfg.cn0_thresholds_db_hz):
        up_thr = float(thr + rate_cfg.hysteresis_db)
        reach.append({
            "tier_bps": float(tier),
            "cn0_thr_db_hz": float(thr),
            "up_thr_db_hz": up_thr,
            "peak_margin_db": float(peak - up_thr),
            "reachable": bool(peak >= up_thr),
        })

    floor_bps = float(rate_cfg.tiers_bps[0])
    cn0_floor = float(rate_cfg.cn0_thresholds_db_hz[0])
    el_floor = float(rate_cfg.el_thresholds_deg[0])
    reached = [s for s in segs if s["rate_bps"] <= floor_bps]
    floor_arrival = reached[0]["t_start_s"] if reached else None
    min_tier = float(rate.min())
    final_rate = segs[-1]["rate_bps"] if segs else float("nan")
    available = (el >= el_min) & (cn0 >= cn0_floor) & (~outage)

    # ③ 自检：切换次数与分析式一致、段长求和等于过境时长
    n_analytic = int(np.ceil(max(total - ev["first_s"], 0.0) / ev["dwell_s"]))
    checks = {
        "n_switch_matches_analytic": ev["n"] == n_analytic,
        "segment_sum_matches_pass": abs(
            sum(s["dur_s"] for s in segs) - total) <= 3 * dt,
        "tier_never_below_floor": bool(min_tier >= floor_bps),
        "outage_within_spec": bool(
            durs_ms.size == 0
            or (durs_ms.min() >= ho_cfg.outage_ms_min - 1e-6
                and durs_ms.max() <= ho_cfg.outage_ms_max + 1e-6)),
    }

    out = {
        "input": {
            "el_min_deg": el_min,
            "beam_km": beam_km,
            "dt_s": dt,
            "noise": noise,
            "seed": cfg.seed,
            "phase_frac": phase,
            "ground_speed_m_s": float(orbit.ground_track_speed_m_s),
            "orbit_altitude_km": float(orbit.cfg.altitude_km),
            "hysteresis_db": float(rate_cfg.hysteresis_db),
            "cn0_noise_std_db": float(link_cfg.cn0_noise_std_db),
        },
        "pass": {
            "duration_s": total,
            "duration_min": total / 60.0,
            "el_max_deg": float(el.max()),
            "range_min_km": float(rng_km.min()),
            "range_max_km": float(rng_km.max()),
            "cn0_max_db_hz": float(cn0.max()),
            "cn0_min_db_hz": float(cn0.min()),
            "window_abs_s": list(geo["window_abs_s"]),
        },
        "visibility_24h": {
            "n_passes": len(wins),
            "durations_s": [float(b - a) for a, b in wins],
            "duty_cycle": float(sum(b - a for a, b in wins)
                                / (cfg.search_hours * 3600.0)),
        },
        "beam": {
            "n_switch": ev["n"],
            "dwell_nominal_s": ev["dwell_s"],
            "switch_times_s": [float(x) for x in ev["times_s"]],
            "first_dwell_s": ev["first_s"],
            "last_dwell_s": (float(total - ev["times_s"][-1])
                             if ev["n"] else 0.0),
        },
        "outage": {
            "n": int(durs_ms.size),
            "ms_min": float(durs_ms.min()) if durs_ms.size else 0.0,
            "ms_mean": float(durs_ms.mean()) if durs_ms.size else 0.0,
            "ms_max": float(durs_ms.max()) if durs_ms.size else 0.0,
            "total_s": float(durs_ms.sum() * 1e-3),
            "duty_cycle": float(durs_ms.sum() * 1e-3 / total),
            "spec_range_ms": [float(ho_cfg.outage_ms_min),
                              float(ho_cfg.outage_ms_max)],
        },
        "tier": {
            "segments": segs,
            "transitions": trans,
            "per_tier": tiers,
            "n_changes": len(trans),
            "n_down": sum(1 for r in trans if r["direction"] == "down"),
            "n_up": sum(1 for r in trans if r["direction"] == "up"),
            "min_tier_bps": min_tier,
            "final_tier_bps": float(final_rate),
            "tier_reach": reach,
            "cn0_peak_clean_db_hz": peak,
            "floor_arrival_s": floor_arrival,
            "floor_arrival_el_deg": (float(np.interp(floor_arrival, t_rel, el))
                                     if floor_arrival is not None else None),
            "floor_intervals": [{"t_start_s": s["t_start_s"],
                                 "dur_s": s["dur_s"]}
                                for s in segs
                                if s["rate_bps"] <= floor_bps],
            "floor_last_entry_s": (reached[-1]["t_start_s"] if reached else None),
            "floor_last_dur_s": (reached[-1]["dur_s"] if reached else 0.0),
            "floor_reached": floor_arrival is not None,
            "tail_s": float(total - (trans[-1]["t_s"] if trans else 0.0)),
        },
        "availability": {
            "available_frac": float(np.mean(available)),
            "geom_ok_frac": float(np.mean(el >= el_min)),
            "cn0_ok_frac": float(np.mean(cn0 >= cn0_floor)),
            "outage_frac": float(np.mean(outage)),
        },
        "floor": {
            "rate_bps": floor_bps,
            "el_deg": el_floor,
            "cn0_db_hz": cn0_floor,
            "cn0_margin_at_end_db": float(cn0[-1] - cn0_floor),
            "feasible_at_pass_end": bool(cn0[-1] >= cn0_floor),
            "terminated_by": "elevation",
        },
        "self_check": checks,
    }
    if keep_series:
        out["_series"] = {"t": t_rel, "el": el, "cn0": cn0,
                          "outage": outage, "rate": rate}
    return out


# --------------------------------------------------------------------------
# 扫描
# --------------------------------------------------------------------------
def sweep_beam(orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min,
               beams=(50.0, 100.0, 200.0, 500.0, 1000.0)) -> list[dict]:
    """波束直径 → 切换次数 / 驻留 / 中断总量（同一过境窗口）。"""
    wins = find_passes(orbit, el_min, cfg)
    rows = []
    for b in beams:
        r = probe(orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min,
                  beam_km=b, passes=wins)
        rows.append({
            "beam_km": float(b),
            "n_switch": r["beam"]["n_switch"],
            "dwell_s": r["beam"]["dwell_nominal_s"],
            "first_dwell_s": r["beam"]["first_dwell_s"],
            "outage_total_s": r["outage"]["total_s"],
            "outage_duty": r["outage"]["duty_cycle"],
            "min_tier_bps": r["tier"]["min_tier_bps"],
        })
    return rows


def sweep_el_min(orbit, link_cfg, rate_cfg, ho_cfg, cfg,
                 el_mins=(10.0, 15.0, 20.0, 25.0, 30.0, 35.0)) -> list[dict]:
    """换星门限 → 过境时长 / 最低档 / 是否掉到最低档（关噪声，纯几何）。"""
    rows = []
    for e in el_mins:
        wins = find_passes(orbit, e, cfg)
        if not wins:
            continue
        r = probe(orbit, link_cfg, rate_cfg, ho_cfg, cfg, e, noise=False,
                  passes=wins)
        rows.append({
            "el_min_deg": float(e),
            "duration_s": r["pass"]["duration_s"],
            "min_tier_bps": r["tier"]["min_tier_bps"],
            "floor_reached": r["tier"]["floor_reached"],
            "tier400_s": next((t["total_s"] for t in r["tier"]["per_tier"]
                               if t["tier_bps"] == 400.0), 0.0),
            "n_changes": r["tier"]["n_changes"],
        })
    return rows


def seed_ensemble(orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min,
                  n: int = 20) -> dict:
    """多种子重复：量化"门限附近档位"对 C/N0 估计噪声的敏感性。

    单个种子只能给出一条轨迹；2.4 kbps 在本链路预算下升档余量接近 0，
    其占时比对种子高度敏感——必须用分布而不是单点值表述。
    """
    rows = []
    for k in range(max(int(n), 1)):
        c = replace(cfg, seed=cfg.seed + k)
        r = probe(orbit, link_cfg, rate_cfg, ho_cfg, c, el_min)
        occ = {t["tier_bps"]: t["fraction"] for t in r["tier"]["per_tier"]}
        rows.append({
            "seed": c.seed,
            "n_changes": r["tier"]["n_changes"],
            "min_tier_bps": r["tier"]["min_tier_bps"],
            "frac_2400": occ.get(2400.0, 0.0),
            "frac_1200": occ.get(1200.0, 0.0),
            "frac_600": occ.get(600.0, 0.0),
            "frac_400": occ.get(400.0, 0.0),
            "outage_duty": r["outage"]["duty_cycle"],
        })

    def agg(key):
        v = np.array([x[key] for x in rows], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1))
                if v.size > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max())}

    return {"n": len(rows), "rows": rows,
            "agg": {k: agg(k) for k in ("n_changes", "min_tier_bps",
                                        "frac_2400", "frac_1200", "frac_600",
                                        "frac_400", "outage_duty")}}


# --------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------
def _setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def fig_timeline(res: dict, rate_cfg: RateConfig, path: Path) -> None:
    """图 A：仰角 / C/N0 / 档位三联图，叠加波束切换与调档时刻。"""
    s = res["_series"]
    t, el, cn0, rate = s["t"], s["el"], s["cn0"], s["rate"]
    sw = res["beam"]["switch_times_s"]
    chg = [r["t_s"] for r in res["tier"]["transitions"]]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1.0, 0.9]})
    for ax in axes:
        for i, x in enumerate(sw):
            ax.axvline(x, color="#9AA0A6", lw=0.5, alpha=0.55,
                       label="波束切换" if i == 0 else None)
        for x in chg:
            ax.axvline(x, color="#A32D2D", lw=0.9, ls=":", alpha=0.85)

    ax = axes[0]
    ax.plot(t, el, color="#185FA5", lw=1.4, label="仰角 el(t)")
    for thr in rate_cfg.el_thresholds_deg:
        ax.axhline(thr, color="#1D9E75", lw=0.7, ls="--", alpha=0.7)
    ax.set_ylabel("仰角（°）")
    ax.set_title(f"单星过境时序（波束 {res['input']['beam_km']:.0f} km，"
                 f"切换 {res['beam']['n_switch']} 次，"
                 f"过境 {res['pass']['duration_s']:.0f} s）", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    ax.plot(t, cn0, color="#EF9F27", lw=1.2, label="C/N0(t)")
    for thr in rate_cfg.cn0_thresholds_db_hz:
        ax.axhline(thr, color="#1D9E75", lw=0.7, ls="--", alpha=0.7)
    ax.set_ylabel("C/N0（dBHz）")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[2]
    ax.plot(t, rate, drawstyle="steps-post", color="#185FA5", lw=1.6)
    ax.set_yscale("log")
    ax.set_yticks(list(rate_cfg.tiers_bps))
    ax.set_yticklabels([str(int(x)) for x in rate_cfg.tiers_bps])
    ax.minorticks_off()
    ax.set_ylim(min(rate_cfg.tiers_bps) * 0.85, max(rate_cfg.tiers_bps) * 1.2)
    ax.set_ylabel("速率档位（bps）")
    ax.set_xlabel("过境时间（s）")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fig_sweeps(beam_rows: list[dict], el_rows: list[dict], path: Path) -> None:
    """图 B：波束直径 → 切换次数；换星门限 → 最低档位。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    d = [r["beam_km"] for r in beam_rows]
    n = [r["n_switch"] for r in beam_rows]
    ax.plot(d, n, "o-", color="#185FA5", lw=1.6)
    ax.set_xscale("log")
    ax.set_ylim(0, max(n) * 1.15)
    ax.set_xlabel("波束直径（km）")
    ax.set_ylabel("单次过境切换次数")
    ax.grid(alpha=0.3)
    for x, y in zip(d, n):
        ax.annotate(str(y), (x, y), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=8)

    ax = axes[1]
    e = [r["el_min_deg"] for r in el_rows]
    m = [r["min_tier_bps"] for r in el_rows]
    ax.step(e, m, where="mid", color="#A32D2D", lw=1.8)
    ax.scatter(e, m, color="#A32D2D", s=26, zorder=3)
    ax.set_xlabel("换星仰角门限（°）")
    ax.set_ylabel("过境最低档位（bps）")
    ax.set_yscale("log")
    ax.set_yticks([400, 600, 1200, 2400])
    ax.set_yticklabels(["400", "600", "1200", "2400"])
    ax.minorticks_off()
    ax.set_ylim(350, 2800)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def md_report(res: dict, clean: dict, beam_rows: list[dict],
              el_rows: list[dict], ens: dict | None = None) -> str:
    """生成可直接粘进论文/报告的 Markdown 表。

    ``res`` 为含 C/N0 测量噪声的实测口径，``clean`` 为关噪声的几何口径——
    前者含抖档，后者是"设计意图上的档位台阶"，两张表分别列出。
    """
    p, b, o, tr, fl = (res["pass"], res["beam"], res["outage"],
                       res["tier"], res["floor"])
    ct = clean["tier"]
    L = [f"## 一、过境与链路（单星，仰角门限 {res['input']['el_min_deg']:.0f}°）", "",
         "| 量 | 值 | 口径 |", "|---|---|---|",
         f"| 连续可服务时长 | **{p['duration_s']:.1f} s**（{p['duration_min']:.1f} min） | el ≥ 门限 |",
         f"| 最大仰角 / 最小斜距 | {p['el_max_deg']:.1f}° / {p['range_min_km']:.0f} km | 几何 |",
         f"| C/N0 区间 | {p['cn0_min_db_hz']:.1f}–{p['cn0_max_db_hz']:.1f} dBHz | "
         f"{'含' if res['input']['noise'] else '不含'}测量噪声 |",
         f"| 24 h 可见次数 / 占空比 | {res['visibility_24h']['n_passes']} 次 / "
         f"{res['visibility_24h']['duty_cycle'] * 100:.2f}% | 单星 |", "",
         "## 二、星内波束切换", "", "| 量 | 值 |", "|---|---|",
         f"| 切换次数 | **{b['n_switch']} 次** |",
         f"| 标称驻留（D/v_g） | **{b['dwell_nominal_s']:.2f} s** |",
         f"| 首/末段不完整驻留 | {b['first_dwell_s']:.2f} s / {b['last_dwell_s']:.2f} s |",
         f"| 单次中断时长 | **{o['ms_min']:.0f}–{o['ms_max']:.0f} ms**（均值 {o['ms_mean']:.0f} ms） |",
         f"| 中断总量 / 占空比 | {o['total_s']:.2f} s / **{o['duty_cycle'] * 100:.2f}%** |", "",
         "## 三、档位台阶（几何口径，关噪声）", "",
         "| 时刻 s | 仰角 ° | 变化 |", "|---|---|---|"]
    for r in ct["transitions"]:
        arrow = "↓" if r["direction"] == "down" else "↑"
        L.append(f"| {r['t_s']:.1f} | {r['el_deg']:.1f} | "
                 f"{int(r['from_bps'])} → {int(r['to_bps'])} {arrow} |")
    if not ct["transitions"]:
        L.append("| — | — | 全程未调档 |")
    L.append("")
    L.append("阶梯进入仰角（升档时刻的仰角；首段按门限计）：")
    L.append("")
    L.append("| 档位 bps | 升档进入仰角 ° | 总时长 s | 单段 s |")
    L.append("|---|---|---|---|")
    first_seg = ct["segments"][0] if ct["segments"] else None
    for row in ct["per_tier"]:
        if row["total_s"] <= 0:
            continue
        up = next((r["el_deg"] for r in ct["transitions"]
                   if r["to_bps"] == row["tier_bps"]
                   and r["direction"] == "up"), None)
        if up is None and first_seg and first_seg["rate_bps"] == row["tier_bps"]:
            up = clean["input"]["el_min_deg"]
        L.append(f"| {int(row['tier_bps'])} | "
                 f"{f'{up:.1f}' if up is not None else '—'} | "
                 f"{row['total_s']:.1f} | {row['mean_s']:.1f} |")

    L += ["", f"档位可达性（峰值 C/N0 = {tr['cn0_peak_clean_db_hz']:.1f} dBHz，"
              f"升档需越过 门限+{res['input']['hysteresis_db']:.1f} dB）：", "",
          "| 档位 bps | C/N0 门限 | 升档门限 | 峰值余量 dB | 几何可达 |",
          "|---|---|---|---|---|"]
    for r in tr["tier_reach"]:
        L.append(f"| {int(r['tier_bps'])} | {r['cn0_thr_db_hz']:.1f} | "
                 f"{r['up_thr_db_hz']:.1f} | {r['peak_margin_db']:+.1f} | "
                 f"{'是' if r['reachable'] else '**否**'} |")

    # 几何不可达却仍有占时比 → 该占比来自 C/N0 估计噪声的"标签迁移"，
    # 不是链路能力。余量小于估计噪声标准差时，此值由判据写法与种子决定。
    sigma = float(res["input"].get("cn0_noise_std_db") or 0.0)
    leak = []
    for r in tr["tier_reach"]:
        if r["reachable"]:
            continue
        occ = next((x for x in tr["per_tier"]
                    if x["tier_bps"] == r["tier_bps"] and x["total_s"] > 0), None)
        if occ:
            leak.append((r, occ))
    if leak:
        L.append("")
        L.append("> **不可达档位的非零占比不作能力结论。** 上表判为几何不可达的档位，"
                 "若在第四节仍有非零占比，那是 C/N0 估计噪声把相邻低档的时间"
                 "改标到该档——链路并未因此获得该速率。")
        for r, occ in leak:
            L.append(f">")
            L.append(f"> - {int(r['tier_bps'])} bps：净余量 "
                     f"{r['peak_margin_db']:+.2f} dB，C/N0 估计噪声 "
                     f"σ = {sigma:.2f} dB，占时 {occ['fraction'] * 100:.1f}%"
                     f"（{occ['total_s']:.1f} s）"
                     + ("，余量 < σ → 该值不可作结论"
                        if abs(r["peak_margin_db"]) < sigma else ""))
        L.append(">")
        L.append("> 判据：净余量 ≥ σ 时档位由几何决定，可引用；余量 < σ 时"
                 "只报**可达/不可达**，不报占时比。")
        L.append(">")
        L.append("> 余量需要多大才能让该档稳定成立，见同目录 "
                 "`w2_tier_margin.md`（`scripts/w2_tier_margin.py` 生成）。")

    L += ["", f"## 四、档位实测（含 C/N0 噪声，seed={res['input']['seed']}）", "",
          f"- 档位变化 **{tr['n_changes']} 次**（降 {tr['n_down']} / 升 {tr['n_up']}）"
          f"，几何口径为 {ct['n_changes']} 次 → 噪声多出 "
          f"{tr['n_changes'] - ct['n_changes']} 次门限附近抖动", "",
          "| 档位 bps | 总时长 s | 占比 | 段数 | 单段均值 s | 最短/最长 s |",
          "|---|---|---|---|---|---|"]
    for row in tr["per_tier"]:
        if row["total_s"] <= 0:
            continue
        L.append(f"| {int(row['tier_bps'])} | {row['total_s']:.1f} | "
                 f"{row['fraction'] * 100:.1f}% | {row['n_segments']} | "
                 f"{row['mean_s']:.1f} | {row['min_s']:.1f}/{row['max_s']:.1f} |")
    short = [s for s in tr["segments"] if s["dur_s"] < 2.0]
    if short:
        L.append("")
        L.append(f"短于 2 s 的段（抖档）{len(short)} 个：" + "、".join(
            f"{s['rate_bps']:.0f} bps @ {s['t_start_s']:.1f} s（{s['dur_s']:.2f} s）"
            for s in short))

    L += ["", "## 五、可行性速率下界", "",
          f"- 最低档 **{fl['rate_bps']:.0f} bps**（仰角 ≥ {fl['el_deg']:.0f}°，"
          f"C/N0 ≥ {fl['cn0_db_hz']:.0f} dBHz）",
          f"- 过境结束时 C/N0 比最低档门限高 {fl['cn0_margin_at_end_db']:.1f} dB → "
          f"最低档**{'仍可用' if fl['feasible_at_pass_end'] else '已失效'}**，"
          f"断链由仰角门限（而非速率）触发",
          f"- 是否在换星前掉到最低档：**{'是' if tr['floor_reached'] else '否'}**；"
          f"首段 {tr['floor_intervals'][0]['t_start_s']:.1f} s 起 "
          f"{tr['floor_intervals'][0]['dur_s']:.1f} s，"
          f"末段 {tr['floor_last_entry_s']:.1f} s 起 "
          f"{tr['floor_last_dur_s']:.1f} s（被换星截断）"
          if tr["floor_reached"] else
          f"- 是否在换星前掉到最低档：**否**；最低档位 "
          f"{int(tr['min_tier_bps'])} bps，未触及 {fl['rate_bps']:.0f} bps 下界"]
    if beam_rows:
        L += ["", "## 六、扫描：波束直径 → 切换", "",
              "| 波束 km | 切换次数 | 标称驻留 s | 中断总量 s | 中断占空比 |",
              "|---|---|---|---|---|"]
        for r in beam_rows:
            L.append(f"| {r['beam_km']:.0f} | {r['n_switch']} | {r['dwell_s']:.2f} | "
                     f"{r['outage_total_s']:.2f} | {r['outage_duty'] * 100:.2f}% |")
    if el_rows:
        L += ["", "## 七、扫描：换星门限 → 最低档位", "",
              "| 门限 ° | 过境时长 s | 最低档 bps | 掉到 400？ | 400 档驻留 s |",
              "|---|---|---|---|---|"]
        for r in el_rows:
            L.append(f"| {r['el_min_deg']:.0f} | {r['duration_s']:.1f} | "
                     f"{int(r['min_tier_bps'])} | "
                     f"{'是' if r['floor_reached'] else '否'} | {r['tier400_s']:.1f} |")
    if ens:
        L += ["", f"## 八、种子集合（n={ens['n']}，同一几何、不同 C/N0 噪声实现）", "",
              "| 指标 | 均值 | 标准差 | 范围 |", "|---|---|---|---|",
              f"| 档位变化次数 | {ens['agg']['n_changes']['mean']:.1f} | "
              f"{ens['agg']['n_changes']['std']:.1f} | "
              f"{ens['agg']['n_changes']['min']:.0f}–{ens['agg']['n_changes']['max']:.0f} |",
              f"| 400 bps 占时比 | {ens['agg']['frac_400']['mean'] * 100:.1f}% | "
              f"{ens['agg']['frac_400']['std'] * 100:.1f}% | "
              f"{ens['agg']['frac_400']['min'] * 100:.0f}–{ens['agg']['frac_400']['max'] * 100:.0f}% |",
              f"| 600 bps 占时比 | {ens['agg']['frac_600']['mean'] * 100:.1f}% | "
              f"{ens['agg']['frac_600']['std'] * 100:.1f}% | "
              f"{ens['agg']['frac_600']['min'] * 100:.0f}–{ens['agg']['frac_600']['max'] * 100:.0f}% |",
              f"| 1200 bps 占时比 | {ens['agg']['frac_1200']['mean'] * 100:.1f}% | "
              f"{ens['agg']['frac_1200']['std'] * 100:.1f}% | "
              f"{ens['agg']['frac_1200']['min'] * 100:.0f}–{ens['agg']['frac_1200']['max'] * 100:.0f}% |",
              f"| 2400 bps 占时比 | {ens['agg']['frac_2400']['mean'] * 100:.1f}% | "
              f"{ens['agg']['frac_2400']['std'] * 100:.1f}% | "
              f"{ens['agg']['frac_2400']['min'] * 100:.0f}–{ens['agg']['frac_2400']['max'] * 100:.0f}% |",
              f"| 中断占空比 | {ens['agg']['outage_duty']['mean'] * 100:.2f}% | "
              f"{ens['agg']['outage_duty']['std'] * 100:.2f}% | "
              f"{ens['agg']['outage_duty']['min'] * 100:.2f}–"
              f"{ens['agg']['outage_duty']['max'] * 100:.2f}% |"]
    return "\n".join(L)


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="单星过境链路时序探针")
    ap.add_argument("--params", default=str(PARAMS))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--beam-km", type=float, default=100.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--el-min", type=float, default=None,
                    help="接入/换星仰角门限，默认取 params 的 10°")
    ap.add_argument("--phase", type=float, default=None,
                    help="首个波束切换相位（0–1，占标称驻留比例）")
    ap.add_argument("--outage-ms-min", type=float, default=None)
    ap.add_argument("--outage-ms-max", type=float, default=None)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--mc", type=int, default=20,
                    help="种子集合规模（0 = 不做）; 用于量化档位对噪声的敏感性")
    args = ap.parse_args(argv)

    params = Path(args.params)
    orbit_cfg, node, link_cfg, rate_cfg, ho_cfg, _ = load_all_configs(
        params.parent)
    orbit = CircularOrbit(orbit_cfg, node)
    cfg = ProbeConfig(dt_s=args.dt, beam_km=args.beam_km, seed=args.seed,
                      noise=not args.no_noise, phase_frac=args.phase,
                      outage_ms_min=args.outage_ms_min,
                      outage_ms_max=args.outage_ms_max)
    el_min = (float(args.el_min) if args.el_min is not None
              else float(rate_cfg.el_thresholds_deg[0]))

    res = probe(orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min,
                keep_series=not args.no_figure)
    clean = probe(orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min, noise=False)
    beam_rows = [] if args.no_sweep else sweep_beam(
        orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min)
    el_rows = [] if args.no_sweep else sweep_el_min(
        orbit, link_cfg, rate_cfg, ho_cfg, cfg)
    ens = (seed_ensemble(orbit, link_cfg, rate_cfg, ho_cfg, cfg, el_min,
                         n=args.mc) if args.mc > 0 else None)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "probe": {k: v for k, v in res.items() if not k.startswith("_")},
        "clean": clean,
        "sweep_beam": beam_rows,
        "sweep_el_min": el_rows,
        "seed_ensemble": ens,
    }
    (out / "w2_pass_probe.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "tier_segments.csv").open("w", encoding="utf-8") as f:
        f.write("t_start_s,t_end_s,dur_s,rate_bps\n")
        for s in res["tier"]["segments"]:
            f.write(f"{s['t_start_s']:.2f},{s['t_end_s']:.2f},"
                    f"{s['dur_s']:.2f},{s['rate_bps']:.0f}\n")
    with (out / "switch_events.csv").open("w", encoding="utf-8") as f:
        f.write("t_s,dwell_s,outage_ms\n")
        switch = res["beam"]["switch_times_s"]
        ho = draw_outages(len(switch), ho_cfg, cfg, seed=cfg.seed + 1)
        for i, x in enumerate(switch):
            nxt = switch[i + 1] if i + 1 < len(switch) else res["pass"]["duration_s"]
            f.write(f"{x:.2f},{nxt - x:.2f},{ho[i]:.0f}\n")
    report = md_report(res, clean, beam_rows, el_rows, ens)
    (out / "w2_pass_probe.md").write_text(report, encoding="utf-8")

    if not args.no_figure:
        _setup_font()
        if beam_rows or el_rows:
            fig_sweeps(beam_rows, el_rows, out / "w2_pass_sweep.png")
        if "_series" in res:
            fig_timeline(res, rate_cfg, out / "w2_pass_timeline.png")

    print(report)
    bad = [k for k, v in res["self_check"].items() if not v]
    print("\n自检：" + ("全部通过" if not bad else f"异常项 {bad}"))
    print(f"产物：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
