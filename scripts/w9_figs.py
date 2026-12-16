"""论文二配图：系统与双通道、求解流程、2x2 因子分解、收敛曲线。

用法：``python scripts/w9_figs.py``
输出：``../output/w8p2/figs/fig1..fig4.png``（300 dpi）
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "output" / "w8p2" / "figs"

plt.rcParams.update({
    "font.family": "SimHei",
    "font.size": 8,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": "#111111",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

INK = "#1A1A1A"
GREY = "#5A5A5A"
LGREY = "#BFBFBF"
BLUE = "#2F5D8A"
BRICK = "#A63A3A"
FILL = "#F4F4F4"
FILL2 = "#E8EDF2"


def canvas(w_cm: float, h_cm: float):
    fig = plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fs=7.6, fc=FILL, ec=GREY, lw=0.8, ls="-",
        bold=False, color=INK, r=1.2, va="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2 if va == "center" else y + h - 2.2, text,
            ha="center", va=va, fontsize=fs, color=color, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.45)
    return p


def arrow(ax, p0, p1, text="", fs=6.8, color=GREY, style="-|>", lw=0.8,
          ls="-", toff=(0, 1.6), rad=0.0, ha="center"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=7,
                        lw=lw, color=color, ls=ls, zorder=4,
                        connectionstyle=f"arc3,rad={rad}",
                        shrinkA=1.5, shrinkB=1.5)
    ax.add_patch(a)
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1],
                text, ha=ha, va="bottom", fontsize=fs, color=color, zorder=5)


CURVE = ROOT / "result" / "tables" / "w9_conv_curve.npz"


def dump_curve() -> None:
    """重算收敛曲线数据：在线（run_lyapunov）与离线（offline_objective_curve）。

    口径与论文 4.3/5.5 一致：积分容量、真实到达、seed=1、1 200 时隙。
    """
    sys.path.insert(0, str(ROOT / "src"))
    from uavsc.loop import load_frozen_link
    from uavsc.onboard.allocator import LyapunovConfig, run_lyapunov
    from uavsc.robustness.convergence import offline_objective_curve
    from uavsc.shared.formulation import OptParams

    params = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    res = run_lyapunov(params, link, ROOT / "params" / "traffic.yaml",
                       LyapunovConfig(), seed=1, duration_s=1200, compute_tops=1.5)
    hist = res["history"]
    obj = np.asarray(hist["obj"], dtype=float)
    feas = np.asarray(hist["feasible"], dtype=bool)
    on = np.where(feas, obj, 0.0)
    # 与 4.3/5.5 同口径：两侧均不计北斗，避免离线择时投放的后见性伪影
    off = offline_objective_curve(params, link, 1.5, 1200.0, params.slot_s,
                                  beidou=False)
    np.savez(CURVE, online=on, offline=off, feas=feas)
    print("curve ->", CURVE.name, f"({on.size} 时隙)")


# --------------------------------------------------------------------------
# 图 1 场景与双通道
# --------------------------------------------------------------------------
def fig1():
    fig, ax = canvas(16.0, 9.8)

    ax.add_patch(FancyBboxPatch((1.2, 28), 31.0, 64, boxstyle="round,pad=0,rounding_size=2",
                                fc="none", ec=LGREY, lw=1.0, ls=(0, (3, 2)), zorder=1))
    ax.text(2.4, 89.6, "机载通导算终端", fontsize=7.6, color=GREY, va="top")

    box(ax, 3.2, 74.0, 15.4, 8.6, "任务级指令 $c$", 7.2)
    box(ax, 3.2, 62.8, 15.4, 8.6, "监管报送 $s$", 7.2)
    box(ax, 3.2, 51.6, 15.4, 8.6, "平台状态 $t$", 7.2)

    box(ax, 21.6, 51.6, 8.8, 31.0, "语义\n提炼\n$\\varphi_k$", 7.2, fc=FILL2)
    for y in (78.3, 67.1):
        arrow(ax, (18.6, y), (21.6, y))
    arrow(ax, (18.6, 55.9), (21.6, 55.9))

    box(ax, 33.4, 51.6, 11.6, 31.0,
        "保障型\n分配器\n\n分层求解\n+ Lyapunov", 6.8, fc="#FFFFFF", lw=1.0)
    arrow(ax, (30.4, 67.1), (33.4, 67.1))

    ax.add_patch(FancyBboxPatch((47.4, 43.0), 25.4, 49,
                                boxstyle="round,pad=0,rounding_size=2",
                                fc="none", ec=LGREY, lw=1.0, ls=(0, (3, 2)), zorder=1))
    ax.text(48.4, 89.6, "双窄带通道", fontsize=7.6, color=GREY, va="top")

    box(ax, 48.8, 70.0, 22.6, 12.4,
        "卫星窄带（主）\n400 bps–2.4 kbps，四档\n$r(t),\\ a(t)\\in\\{0,1\\}$",
        6.6, fc="#FFFFFF", lw=1.0)
    box(ax, 48.8, 46.0, 22.6, 17.0,
        "北斗短报文（补报）\n区域帧 14 000 bit\n全球帧 560 bit\n≤ 1 帧/min，令牌桶",
        6.0, fc="#FFFFFF", lw=1.0)
    arrow(ax, (45.0, 79.0), (48.8, 76.5))
    arrow(ax, (45.0, 57.0), (48.8, 55.5))

    box(ax, 78.0, 66.0, 19.8, 17.0, "监管平台\n报送间隔 / 字段完整度\n逐时隙判定", 6.8, fc=FILL2)
    box(ax, 78.0, 43.0, 19.8, 17.0, "任务方\n指令零误解\n$T_c\\leq 0.5$ s", 6.8, fc=FILL2)
    arrow(ax, (71.4, 77.0), (78.0, 74.5))
    arrow(ax, (71.4, 55.0), (78.0, 51.5), rad=-0.1)

    # 链路时序
    ax.text(1.2, 24.8, "冻结链路状态 $L(t)=\\{r(t),a(t)\\}$（$\\Delta t=1$ s）",
            fontsize=7.0, color=INK, va="center")
    ax.add_patch(Rectangle((1.2, 6.0), 96.6, 14.5, fc="#FFFFFF", ec=LGREY, lw=0.6, zorder=1))
    levels = [(0, 21, 0.55, "400 bps"), (21, 40, 0.80, "600 bps"),
              (40, 52, 0.35, "400 bps"), (52, 74, 1.00, "2.4 kbps"),
              (74, 96, 0.70, "1.2 kbps")]
    for x0, x1, lv, lab in levels:
        ax.plot([1.2 + x0, 1.2 + x1], [6.0 + lv * 12.4, 6.0 + lv * 12.4],
                color=BLUE, lw=1.2, zorder=3)
        ax.plot([1.2 + x0, 1.2 + x0], [6.0, 6.0 + lv * 12.4], color=BLUE, lw=1.2, zorder=3)
        ax.text(1.2 + (x0 + x1) / 2, 7.4, lab, fontsize=5.8, color=GREY, ha="center")
    for xc in (28, 62):
        ax.add_patch(Rectangle((1.2 + xc, 6.0), 3.2, 14.5, fc=BRICK, alpha=0.15,
                               ec="none", zorder=2))
        ax.text(1.2 + xc + 1.6, 4.2, "中断", fontsize=6.0, color=BRICK, ha="center")
    ax.text(96.4, 21.8, "$t$", fontsize=7.0, color=INK, ha="right")

    fig.savefig(OUT / "fig1_scene.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 图 2 求解流程
# --------------------------------------------------------------------------
def fig2():
    fig, ax = canvas(16.0, 9.2)

    box(ax, 1.5, 63, 15.0, 19,
        "链路状态 $L(t)$\n与队列 $Q_k(t)$", 6.9, fc=FILL)
    box(ax, 20.0, 63, 18.0, 19,
        "外层枚举\n通道指派×北斗帧数\n（至多 4 组合）", 6.7, fc=FILL)
    box(ax, 41.5, 63, 18.0, 19,
        "内层凸子问题\nSLSQP 解 $\\varphi$\n（固定外层组合）", 6.7, fc=FILL)
    box(ax, 62.5, 63, 15.5, 19,
        "可行域判定\nC1–C4\n（不可行即剔除）", 6.4, fc="#FFFFFF", lw=1.0)
    box(ax, 81.5, 63, 17.0, 19,
        "比较取优\n输出 $\\varphi^*,n_B^*$", 6.9, fc=FILL2, lw=1.0)

    arrow(ax, (16.5, 72.5), (20.0, 72.5))
    arrow(ax, (38.0, 72.5), (41.5, 72.5))
    arrow(ax, (59.5, 72.5), (62.5, 72.5))
    arrow(ax, (78.0, 72.5), (81.5, 72.5))

    # 令牌桶：与外层枚举双向
    box(ax, 20.0, 38, 18.0, 14,
        "北斗令牌桶\n每 60 时隙补 1 帧", 6.4, fc="none", ls=(0, (3, 2)))
    ax.annotate("", xy=(29.0, 63), xytext=(29.0, 52),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.7, color=GREY,
                                mutation_scale=6))
    ax.text(30.4, 57.6, "取用 / 扣减", fontsize=5.8, color=GREY, ha="left")

    # 目标式
    box(ax, 41.5, 38, 18.0, 14,
        "每时隙最小化\n$\\Delta L(t)+V\\sum_k w_k v_k(\\varphi_k)$", 6.5,
        fc="#FFFFFF", lw=1.0, ls=(0, (4, 2)))
    arrow(ax, (50.5, 52), (50.5, 63), color=GREY, lw=0.6, ls=(0, (3, 2)))
    ax.text(51.2, 57.6, "决策目标", fontsize=5.8, color=GREY, ha="left")

    # 队列反馈
    box(ax, 62.0, 16, 36.5, 15,
        "队列更新 $Q_k\\leftarrow\\max(0,Q_k-b_k)$\n未发送比特入队，形成跨时隙补偿",
        6.4, fc=FILL)
    arrow(ax, (90.0, 63), (90.0, 31), color=GREY, lw=0.6)
    arrow(ax, (62.0, 23.5), (9.0, 23.5), color=GREY, lw=0.6)
    arrow(ax, (9.0, 23.5), (9.0, 63), color=GREY, lw=0.6)
    ax.text(35.0, 25.0, "队列状态回填", fontsize=6.0, color=GREY, ha="center")

    ax.text(1.5, 7.0,
            "离线：外层枚举 + 内层 SLSQP，取全时隙最优，作为性能上界；"
            "在线：只用当前时隙状态，单步决策",
            fontsize=6.4, color=GREY, va="center")

    fig.savefig(OUT / "fig2_flow.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 图 3 2x2 因子分解
# --------------------------------------------------------------------------
def fig3():
    fig, ax = canvas(13.5, 8.6)

    x1, x2, w = 23.0, 58.0, 30.0
    y1, y2, h = 50.0, 18.0, 25.0
    cells = [((x1, y1), 0.9183, "S2 + 保障型分配", True),
             ((x2, y1), 0.8489, "S2 + 静态优先级", False),
             ((x1, y2), 0.0000, "S0 + 保障型分配", False),
             ((x2, y2), 0.0000, "S0 + 静态优先级", False)]
    for (x, y), v, lab, hi in cells:
        ax.add_patch(Rectangle((x, y), w, h, fc="#DCE6F0" if hi else "#FAFAFA",
                               ec=BLUE if hi else LGREY, lw=1.3 if hi else 0.8, zorder=2))
        ax.text(x + w / 2, y + h * 0.60, f"{v:.4f}", ha="center", va="center",
                fontsize=13, color=INK, family="DejaVu Serif")
        ax.text(x + w / 2, y + h * 0.24, lab, ha="center", va="center",
                fontsize=6.4, color=INK if hi else GREY)

    # 列标签
    ax.text(x1 + w / 2, 79.5, "保障型分配", fontsize=7.4, ha="center")
    ax.text(x2 + w / 2, 79.5, "静态优先级", fontsize=7.4, ha="center", color=GREY)
    ax.text(37.5, 86.0, "分配机制 →", fontsize=6.8, color=GREY, ha="center")

    # 行标签
    ax.text(9.0, y1 + h / 2 + 2.2, "S2", fontsize=7.6, ha="center")
    ax.text(9.0, y1 + h / 2 - 2.6, "语义提炼", fontsize=6.8, ha="center", color=GREY)
    ax.text(9.0, y2 + h / 2 + 2.2, "S0", fontsize=7.6, ha="center")
    ax.text(9.0, y2 + h / 2 - 2.6, "原始比特流", fontsize=6.8, ha="center", color=GREY)

    # 主效应
    ax.annotate("", xy=(x1, 94.0), xytext=(x2 + w, 94.0),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=BRICK,
                                mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text((x1 + x2 + w) / 2, 95.4, "语义提炼主效应 0.8836（96.2%）", fontsize=6.8,
            color=BRICK, ha="center", va="bottom")

    ax.annotate("", xy=(92.5, y1), xytext=(92.5, y2 + h),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=BLUE,
                                mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(93.6, (y1 + y2 + h) / 2, "分配主效应\n0.0347（3.8%）", fontsize=6.4,
            color=BLUE, ha="left", va="center", linespacing=1.4)

    ax.text(37.5, 8.5,
            "交互项 +0.0694，数值上恒等于 (a)-(d1)；下排两格同为 0，属地板效应，不作显著性判定",
            fontsize=6.2, color=GREY, ha="center")

    fig.savefig(OUT / "fig3_factorial.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 图 4 收敛曲线
# --------------------------------------------------------------------------
def fig4():
    if not CURVE.exists():
        dump_curve()
    d = np.load(CURVE)
    on, off, feas = d["online"], d["offline"], d["feas"].astype(bool)
    n = on.size
    t = np.arange(1, n + 1)
    c_on = np.cumsum(on) / t
    c_off = np.cumsum(off) / t

    fig = plt.figure(figsize=(16 / 2.54, 7.8 / 2.54))
    ax = fig.add_axes([0.088, 0.165, 0.895, 0.79])

    ax.plot(t, c_off, color=GREY, lw=1.0, ls=(0, (5, 2)), zorder=3,
            label=f"离线最优（累计均值 {c_off[-1]:.4f}）")
    ax.plot(t, c_on, color=BLUE, lw=1.5, zorder=4,
            label=f"Lyapunov 在线（累计均值 {c_on[-1]:.4f}）")

    ax.axvline(117, color=BRICK, lw=0.7, ls=(0, (2, 2)), zorder=2)
    ax.text(126, 0.735, "收敛窗口 117 时隙", fontsize=6.2, color=BRICK, va="bottom")

    # 不可行时隙 rug
    bad = t[~feas]
    ax.plot(bad, np.full(bad.size, 0.518), "|", color=BRICK, ms=3.4, mew=0.7, zorder=5)
    ax.text(700, 0.545, f"不可行时隙 {bad.size}/{n}（占 {100*bad.size/n:.1f}%）",
            fontsize=6.0, color=BRICK, va="center", ha="center")

    ax.set_xlabel("时隙 $t$（$\\Delta t=1$ s）", fontsize=7.4)
    ax.set_ylabel("可投递效用（累计均值）", fontsize=7.4)
    ax.set_xlim(1, n)
    ax.set_ylim(0.50, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(labelsize=6.6, length=2.4, width=0.6)
    ax.grid(True, color="#E8E8E8", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.998, 0.72), fontsize=6.2,
              frameon=False, handlelength=2.4, borderaxespad=0.0)

    fig.savefig(OUT / "fig4_convergence.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if "--refresh-curve" in sys.argv or not CURVE.exists():
        dump_curve()
    fig1(); print("fig1 ok")
    fig2(); print("fig2 ok")
    fig3(); print("fig3 ok")
    fig4(); print("fig4 ok")
    for p in sorted(OUT.glob("fig*.png")):
        print(p.name, f"{p.stat().st_size/1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
