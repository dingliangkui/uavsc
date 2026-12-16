"""生成 W2 图表（仰角/驻留/中断/档位/C-N0/流量）。

用法::

    python scripts/w2_figures.py

产出 ``result/figures/w2_*.png``，全部由脚本一键重生成（W8 回归要求）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.channel.handover import HandoverProcess  # noqa: E402
from uavsc.channel.link import cn0_db_hz  # noqa: E402
from uavsc.channel.rate import compare_hysteresis, select_rate  # noqa: E402
from uavsc.channel.state import (LTParams, LinkStateProcess,  # noqa: E402
                                 load_all_configs)  # noqa: E402
from uavsc.traj.orbit import sample_times  # noqa: E402

FIG = ROOT / "result" / "figures"
PARAMS = ROOT / "params"
DURATION = 1200.0
DT = 0.02


def _setup_font() -> None:
    for name in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
        try:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:  # noqa: BLE001
            continue


def fig_orbit(orbit, el_min: float) -> None:
    """图 1：仰角序列与可见窗口（单星几何）。"""
    t = sample_times(orbit.period_s, 2.0)
    el = orbit.elevation_deg(t)
    wins = orbit.service_windows(t, el_min)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(t / 60.0, el, lw=1.2, color="#185FA5", label="仰角 el(t)")
    ax.axhline(el_min, color="#A32D2D", ls="--", lw=1.0,
               label=f"服务门限 {el_min:.0f}°")
    for i, (a, b) in enumerate(wins):
        ax.axvspan(a / 60.0, b / 60.0, color="#1D9E75", alpha=0.16,
                   label="可见窗口" if i == 0 else None)
    ax.set_xlabel("时间（min）")
    ax.set_ylabel("仰角（°）")
    ax.set_title(f"W2.1  LEO 单星仰角与可见窗口（h=600 km, i=53°, "
                 f"周期 {orbit.period_s/60:.1f} min）")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "w2_01_orbit_elevation.png", dpi=140)
    plt.close(fig)


def fig_dwell(orbit) -> None:
    """图 2：驻留时间与文献 [17] 对照。"""
    rows = orbit.dwell_comparison()
    beams = [f"{r['beam_km']:.0f} km" for r in rows]
    model = [r["model_s"] for r in rows]
    lit = [r["lit17_s"] for r in rows]
    x = np.arange(len(beams))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    b1 = ax.bar(x - w / 2, model, w, label="本模型（地面轨迹速度）",
                color="#185FA5")
    b2 = ax.bar(x + w / 2, lit, w, label="文献 [17]", color="#BA7517")
    ax.bar_label(b1, fmt="%.1f s", fontsize=9)
    ax.bar_label(b2, fmt="%.0f s", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(beams)
    ax.set_ylabel("波束驻留时间（s）")
    ax.set_title(f"W2.1  驻留时间对照：本模型 / 文献 [17]"
                 f"（偏差比 {rows[0]['ratio']:.2f}，溯源见报告）")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "w2_02_dwell_compare.png", dpi=140)
    plt.close(fig)


def fig_handover(ho) -> None:
    """图 3：切换中断时长分布。"""
    wins = ho.outage_windows(DURATION)
    durs = np.array([d for _, d in wins])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    axes[0].hist(durs, bins=24, color="#534AB7", alpha=0.85, edgecolor="white")
    axes[0].axvline(139, color="#A32D2D", ls="--", lw=1.0, label="文献下限 139 ms")
    axes[0].axvline(384, color="#A32D2D", ls="--", lw=1.0, label="文献上限 384 ms")
    axes[0].set_xlabel("中断时长（ms）")
    axes[0].set_ylabel("频次")
    axes[0].set_title(f"W2.2  中断时长分布（n={durs.size}）")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    times = np.array([t for t, _ in wins])
    gap = np.diff(times)
    axes[1].plot(times[1:] / 60.0, gap, lw=1.0, color="#0F6E56")
    axes[1].axhline(ho.cfg.period_s, color="#A32D2D", ls="--", lw=1.0,
                    label=f"标称周期 {ho.cfg.period_s:.0f} s")
    axes[1].set_xlabel("时间（min）")
    axes[1].set_ylabel("切换间隔（s）")
    axes[1].set_title("W2.2  切换间隔恒为 15 s")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "w2_03_handover.png", dpi=140)
    plt.close(fig)


def fig_cn0(state, rate_cfg) -> None:
    """图 4：C/N0 时间序列与档位门限。"""
    t = state["t_s"]
    cn0 = state["cn0_db_hz"]
    idx = slice(0, min(t.size, int(90.0 / DT)))       # 取前 90 s 局部放大
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(t[idx], cn0[idx], lw=0.9, color="#185FA5", label="C/N0(t)")
    colors = ["#888780", "#BA7517", "#D85A30", "#A32D2D"]
    for thr, c in zip(rate_cfg.cn0_thresholds_db_hz, colors):
        ax.axhline(thr, color=c, ls=":", lw=1.0, label=f"档位门限 {thr:.0f} dBHz")
    ax.set_xlabel("时间（s）")
    ax.set_ylabel("C/N0（dBHz）")
    ax.set_xlim(t[idx][0], t[idx][-1])
    ax.set_title("W2.4  C/N0 序列与档位门限（前 90 s 局部放大，含 AR(1) 测量噪声）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "w2_04_cn0.png", dpi=140)
    plt.close(fig)


def fig_rate_hysteresis(state, rate_cfg) -> None:
    """图 5：档位时序——迟滞开/关对比（任务 2.3 核心图）。"""
    el, cn0 = state["el_deg"], state["cn0_db_hz"]
    r_off = select_rate(el, cn0, rate_cfg, hysteresis=False)
    r_on = select_rate(el, cn0, rate_cfg, hysteresis=True)
    t = state["t_s"]
    idx = slice(0, min(t.size, int(200.0 / DT)))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    for ax, r, title, col in (
            (axes[0], r_off, "无迟滞：门限附近剧烈抖档", "#A32D2D"),
            (axes[1], r_on, "有迟滞：档位稳定", "#0F6E56")):
        ax.step(t[idx], r[idx], where="post", lw=0.9, color=col)
        ax.set_ylabel("档位（bps）")
        ax.set_title(f"W2.3  {title}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_yticks([0, 400, 600, 1200, 2400])
    axes[1].set_xlabel("时间（s）")
    fig.suptitle("W2.3  速率档位 r(t)：迟滞开/关对照（前 200 s）", y=0.98)
    fig.tight_layout()
    fig.savefig(FIG / "w2_05_rate_hysteresis.png", dpi=140)
    plt.close(fig)


def fig_hysteresis_bars(state, rate_cfg) -> None:
    """图 6：迟滞效果柱状对比 + 噪声相关性扫描。"""
    el, cn0 = state["el_deg"], state["cn0_db_hz"]
    rows = compare_hysteresis(el, cn0, rate_cfg, dt_s=DT)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    labels = ["无迟滞", "有迟滞"]
    n = [r["n_switch"] for r in rows]
    chat = [r["chatter_per_s"] for r in rows]
    b = axes[0].bar(labels, n, color=["#A32D2D", "#0F6E56"], width=0.5)
    axes[0].bar_label(b, fontsize=9)
    axes[0].set_ylabel("档位切换次数")
    axes[0].set_title(f"W2.3  切换次数（降幅 {rows[1]['reduction_pct']:.1f}%）")
    axes[0].grid(axis="y", alpha=0.25)

    taus = [0.0, 0.2, 1.0, 5.0, 10.0]
    rng_km = np.linspace(600, 2000, el.size)
    n_off, n_on = [], []
    for tau in taus:
        c = cn0_db_hz(rng_km, el, LinkConfigStub(), rng=np.random.default_rng(5),
                      dt_s=DT, corr_s=tau)
        n_off.append(int(np.count_nonzero(np.diff(
            select_rate(el, c, rate_cfg, hysteresis=False)) != 0)))
        n_on.append(int(np.count_nonzero(np.diff(
            select_rate(el, c, rate_cfg, hysteresis=True)) != 0)))
    x = np.arange(len(taus))
    w = 0.36
    axes[1].bar(x - w / 2, n_off, w, label="无迟滞", color="#A32D2D")
    axes[1].bar(x + w / 2, n_on, w, label="有迟滞", color="#0F6E56")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{t:.1f}" for t in taus])
    axes[1].set_xlabel("噪声相关时间 τ（s）")
    axes[1].set_ylabel("切换次数")
    axes[1].set_title("W2.3  抖动来源：C/N0 噪声相关性")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "w2_06_hysteresis_bars.png", dpi=140)
    plt.close(fig)


class LinkConfigStub:
    """仅用于噪声相关性扫描的轻量 LinkConfig 替身。"""

    freq_ghz = 2.0
    bandwidth_hz = 1e6
    tx_power_dbw = 2.0
    tx_gain_dbi = 0.0
    rx_gain_dbi = 10.0
    noise_temp_k = 700.0
    atm_zenith_db = 0.3
    atm_el_weight = 0.55
    cn0_noise_std_db = 0.6
    cn0_noise_corr_s = 0.2

    @property
    def eirp_dbw(self) -> float:
        return self.tx_power_dbw + self.tx_gain_dbi

    @property
    def noise_density_dbw_hz(self) -> float:
        import math

        return 10.0 * math.log10(1.380649e-23 * self.noise_temp_k)


def fig_traffic() -> None:
    """图 7：三类业务流量时序。"""
    from uavsc.traffic.generator import TrafficConfig, TrafficGenerator

    cfg = TrafficConfig.from_yaml(PARAMS / "traffic.yaml")
    gen = TrafficGenerator(cfg, seed=20261012)
    dur = 900.0
    ev = gen.generate(dur)
    names = {"c": "指令（硬保障）", "s": "监管报送（法规）",
             "t": "任务语义（尽力）"}
    colors = {"c": "#A32D2D", "s": "#185FA5", "t": "#1D9E75"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.6), sharex=True)
    for ax, k in zip(axes, ("c", "s", "t")):
        tt = ev[k]
        ax.vlines(tt, 0, 1, color=colors[k], lw=0.9)
        ax.set_ylim(0, 1.2)
        ax.set_yticks([])
        ax.set_ylabel(f"{k} 类", rotation=0, labelpad=18)
        ax.set_title(f"{names[k]}：{tt.size} 次事件 / {dur:.0f}s "
                     f"（{tt.size/dur:.4f} Hz）", fontsize=10, loc="left")
        ax.grid(axis="x", alpha=0.2)
    axes[-1].set_xlabel("时间（s）")
    fig.suptitle("W2.6  三类业务流量过程（c 突发簇发 / s 严格 1 Hz / t 事件+心跳）",
                 y=0.98)
    fig.tight_layout()
    fig.savefig(FIG / "w2_07_traffic.png", dpi=140)
    plt.close(fig)


def main() -> int:
    _setup_font()
    FIG.mkdir(parents=True, exist_ok=True)

    orbit_cfg, node, link_cfg, rate_cfg, ho_cfg, traffic_cfg = \
        load_all_configs(PARAMS)
    orbit = LinkStateProcess(orbit_cfg, node, link_cfg, rate_cfg, ho_cfg,
                             traffic_cfg,
                             LTParams(duration_s=DURATION, dt_s=DT)).orbit
    el_min = float(rate_cfg.el_thresholds_deg[0])
    ho = HandoverProcess(ho_cfg, seed=20261012 + 3)

    state = LinkStateProcess(orbit_cfg, node, link_cfg, rate_cfg, ho_cfg,
                             traffic_cfg,
                             LTParams(duration_s=DURATION, dt_s=DT)).sample()

    jobs = [
        ("w2_01_orbit_elevation", lambda: fig_orbit(orbit, el_min)),
        ("w2_02_dwell_compare", lambda: fig_dwell(orbit)),
        ("w2_03_handover", lambda: fig_handover(ho)),
        ("w2_04_cn0", lambda: fig_cn0(state, rate_cfg)),
        ("w2_05_rate_hysteresis", lambda: fig_rate_hysteresis(state, rate_cfg)),
        ("w2_06_hysteresis_bars", lambda: fig_hysteresis_bars(state, rate_cfg)),
        ("w2_07_traffic", fig_traffic),
    ]
    for name, fn in jobs:
        fn()
        print(f"[ok] {FIG / (name + '.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
