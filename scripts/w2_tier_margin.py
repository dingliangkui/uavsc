"""档位可达上限的敏感性分析 —— 回答"2.4 kbps 档该不该作为定量结论"。

现象
----
现状配置下 2400 bps 档的 C/N0 门限为 55 dBHz，迟滞对**升档侧**同样加
1.5 dB，实际需 56.5 dBHz；单星过境干净 C/N0 峰值仅 56.20 dBHz，净余量
−0.30 dB。于是：

* **干净序列**（仅几何）：2400 档占时 0.0%，1200 档占 47.7%；
* **含噪序列**（σ=0.6 dB） ：2400 档占时 22.8%，1200 档 27.0%。

两者"1200 及以上"合计 47.7% vs 49.8%——几乎相同。说明噪声**不创造容量**，
只是把 1200 档的时间改标成名义更高的档位；而该档位的几何余量为负，
物理上撑不住。所以 2400 档的 22% 不能作为能力写进结论。

判据
----
档位结论可信与否，取决于**净余量是否大于 1 个 C/N0 估计噪声标准差**：

* 净余量 < σ：占时比由判据写法与随机种子决定 → 只报可达/不可达，不报占比；
* 净余量 ≥ σ：由几何决定 → 可引用。

本脚本给出可复现的三段证据与一张敏感性图，不改动库代码：

1. 干净 / 含噪两种口径下的档位占时比对照；
2. 四种候选处置（对称迟滞 / 非对称 / 放宽门限 / 抬 EIRP）的后果；
3. EIRP 扫描：净余量从 −0.30 dB 抬到 +1.70 dB 时 2400 档如何由"假"变"真"。

注：EIRP 在 C/N0 中是以 dB 线性相加的，故扫描直接用基线序列平移 Δ dB，
不重算路径损耗——同一 Δ 下干净与含噪序列保持相同噪声实现，可比性更强。

用法::
    python scripts/w2_tier_margin.py                     # 打印 + 出图 + 出 md
    python scripts/w2_tier_margin.py --no-figure
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from uavsc.channel.link import cn0_db_hz                     # noqa: E402
from uavsc.channel.rate import count_switches, select_rate    # noqa: E402
from uavsc.traj.orbit import CircularOrbit                  # noqa: E402
from w2_pass_probe import (ProbeConfig, load_all_configs,   # noqa: E402
                           sample_pass)

PARAMS = ROOT / "params"
OUT = ROOT / "result" / "pass_probe"

CLEAN_C = "#1F6FB2"
NOISY_C = "#EF9F27"


def select_asym(el: np.ndarray, cn0: np.ndarray,
                tiers: tuple[float, ...],
                thr_el: tuple[float, ...], thr_cn0: tuple[float, ...],
                up_db: float, down_db: float,
                up_deg: float, down_deg: float) -> np.ndarray:
    """升/降档余量可分别设定的档位选择（复刻 rate.select_rate 的规则）。"""
    def cap(e: float, c: float) -> int:
        i_e = max([i for i, t in enumerate(thr_el) if e >= t], default=-1)
        i_c = max([i for i, t in enumerate(thr_cn0) if c >= t], default=-1)
        return min(i_e, i_c)

    out = np.zeros(el.size, dtype=np.float64)
    cur = cap(float(el[0]), float(cn0[0]))
    out[0] = tiers[cur] if cur >= 0 else 0.0
    for k in range(1, el.size):
        e, c = float(el[k]), float(cn0[k])
        if cur < 0:
            cur = cap(e, c)
            out[k] = tiers[cur] if cur >= 0 else 0.0
            continue
        best = cur
        for j in range(cur + 1, len(tiers)):
            if e >= thr_el[j] + up_deg and c >= thr_cn0[j] + up_db:
                best = j
        if best > cur:
            cur = best
        elif e < thr_el[cur] - down_deg or c < thr_cn0[cur] - down_db:
            cur = cap(e, c)
        out[k] = tiers[cur] if cur >= 0 else 0.0
    return out


def occupancy(rate: np.ndarray, tiers: tuple[float, ...], dt: float) -> dict:
    tot = rate.size * dt
    return {t: float(np.count_nonzero(rate == t)) * dt / tot for t in tiers}


def build_context():
    orbit_cfg, node, link_cfg, rate_cfg, _, _ = load_all_configs(PARAMS)
    orbit = CircularOrbit(orbit_cfg, node)
    pcfg = ProbeConfig(dt_s=0.02, beam_km=100.0, seed=20261116, noise=True)
    el_min = float(rate_cfg.el_thresholds_deg[0])
    win = max(orbit.service_windows(np.arange(0.0, 24 * 3600.0, 1.0), el_min),
              key=lambda w: w[1] - w[0])
    geo = sample_pass(orbit, win, el_min, pcfg)
    return geo, pcfg, link_cfg, rate_cfg


def sweep_eirp(el, rng_km, link_cfg, rate_cfg, sigma, seeds=8,
               d_grid=None):
    """按 EIRP 增量扫描；EIRP 在 C/N0 中线性相加，故直接平移基线序列。"""
    thr, thr_el = rate_cfg.cn0_thresholds_db_hz, rate_cfg.el_thresholds_deg
    tiers, hd, hb = rate_cfg.tiers_bps, rate_cfg.hysteresis_deg, rate_cfg.hysteresis_db
    up_need = thr[-1] + hb

    clean0 = cn0_db_hz(rng_km, el, link_cfg, rng=None, noise_std_db=0.0)
    noisy0 = [cn0_db_hz(rng_km, el, link_cfg,
                        rng=np.random.default_rng(7000 + i),
                        noise_std_db=sigma) for i in range(seeds)]

    if d_grid is None:
        d_grid = np.round(np.arange(0.0, 2.001, 0.25), 2)

    rows = []
    for d in d_grid:
        rc = select_asym(el, clean0 + d, tiers, thr_el, thr, hb, hb, hd, hd)
        oc = occupancy(rc, tiers, 1.0)
        occ, sw = [], []
        for n0 in noisy0:
            rn = select_asym(el, n0 + d, tiers, thr_el, thr, hb, hb, hd, hd)
            occ.append(occupancy(rn, tiers, 1.0)[2400.0])
            sw.append(count_switches(rn))
        rows.append({
            "eirp_dbw": link_cfg.tx_power_dbw + float(d),
            "margin_db": float((clean0 + d).max()) - up_need,
            "clean_2400": oc[2400.0],
            "noisy_2400": float(np.mean(occ)),
            "noisy_2400_std": float(np.std(occ)),
            "clean_sw": count_switches(rc),
            "noisy_sw": float(np.mean(sw)),
            "clean_1200": oc[1200.0],
        })
    return rows


def fig_margin(rows: list[dict], sigma: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False

    m = np.array([r["margin_db"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=160)

    def shade(axx):
        axx.axvspan(m.min() - 0.2, 0.0, color="#F4C7C3", alpha=0.55, lw=0)
        axx.axvspan(0.0, sigma, color="#FBE3B8", alpha=0.75, lw=0)
        axx.axvline(0.0, color="#B03A2E", lw=1.0, ls="--")
        axx.axvline(sigma, color="#B9770E", lw=1.0, ls=":")
        axx.grid(alpha=0.28, lw=0.6)

    # (a) 2400 档占时比
    a = ax[0]
    shade(a)
    a.plot(m, [r["clean_2400"] * 100 for r in rows], "-o", ms=3.6, lw=1.7,
           color=CLEAN_C, label="干净序列（仅几何）")
    a.errorbar(m, [r["noisy_2400"] * 100 for r in rows],
               yerr=[r["noisy_2400_std"] * 100 for r in rows],
               fmt="--s", ms=3.6, lw=1.7, capsize=2.4, color=NOISY_C,
               label="含噪序列（σ=%.1f dB）" % sigma)
    a.set_xlabel("2400 bps 档净余量（dB）")
    a.set_ylabel("2400 bps 档占时比（%）")
    a.set_title("(a) 余量不足时噪声虚增容量", fontsize=10.5)
    a.annotate("结论不可引用", xy=(sigma * 0.5, a.get_ylim()[1] * 0.52),
               ha="center", fontsize=8.5, color="#8A5A00")
    a.annotate("几何不可达", xy=(-0.04, a.get_ylim()[1] * 0.52),
               ha="right", fontsize=8.5, color="#8C2B22")
    a.legend(fontsize=8.5, loc="lower right", frameon=False)

    # (b) 档位切换次数
    b = ax[1]
    shade(b)
    b.plot(m, [r["clean_sw"] for r in rows], "-o", ms=3.6, lw=1.7,
           color=CLEAN_C, label="干净序列")
    b.plot(m, [r["noisy_sw"] for r in rows], "--s", ms=3.6, lw=1.7,
           color=NOISY_C, label="含噪序列")
    b.set_xlabel("2400 bps 档净余量（dB）")
    b.set_ylabel("过境期内档位切换次数")
    b.set_title("(b) 余量转正后抖动收敛", fontsize=10.5)
    b.legend(fontsize=8.5, loc="upper right", frameon=False)

    fig.suptitle("单星过境 100 km 波束：档位结论对链路余量的敏感性",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_md(rows, sigma, cur_margin, geo, el_min, path, lt_rows=None) -> None:
    L = ["# 2.4 kbps 档的链路余量需求（敏感性分析）", "",
         f"- 来源：`scripts/w2_tier_margin.py` 生成，勿手改",
         f"- 几何：单星过境 {geo['duration_s']:.1f} s，100 km 波束，"
         f"仰角门限 {el_min:.0f}°",
         f"- C/N0 估计噪声 σ = {sigma:.2f} dB", "",
         "## 判据", "",
         "档位占时比能否引用，取决于净余量是否大于 σ：",
         "",
         "| 净余量 | 含义 | 可否引用 |",
         "|---|---|---|",
         "| < 0 | 几何不可达，链路撑不住该档 | 只报不可达 |",
         f"| 0 – σ | 靠噪声越过门限后锁存 | **不可引用** |",
         f"| ≥ σ | 由几何决定，噪声只影响边界平滑 | 可引用 |",
         "", "## 扫描结果", "",
         "| EIRP dBW | 净余量 dB | 干净 2400 占时 | 含噪 2400 占时 | "
         "干净切换 | 含噪切换 |", "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['eirp_dbw']:.2f} | {r['margin_db']:+.2f} | "
                 f"{r['clean_2400']*100:.1f}% | "
                 f"{r['noisy_2400']*100:.1f}% | "
                 f"{r['clean_sw']} | {r['noisy_sw']:.1f} |")
    L += ["", "## 结论", "",
          f"1. 现状 EIRP {rows[0]['eirp_dbw']:.1f} dBW 时净余量 "
          f"{cur_margin:+.2f} dB < σ = {sigma:.2f} dB，"
          f"2400 档干净口径占时 0%、含噪口径 "
          f"{rows[0]['noisy_2400']*100:.1f}%——后者是噪声把 1200 档的时间"
          f"改标而来，不作能力结论。",
          "2. 「1200 及以上」的合计占时比在两种口径下几乎不变，"
          "佐证噪声不创造容量。",
          "3. 余量增至约 2σ 后，干净与含噪两条曲线重合，"
          "此时 2400 档才由几何决定、可写入结论；"
          "对应 EIRP 需从 "
          f"{rows[0]['eirp_dbw']:.1f} dBW 抬到 "
          f"{next((r['eirp_dbw'] for r in rows if r['margin_db'] >= 2 * sigma), float('nan')):.1f} dBW。",
          "", "> 本分析不改任何库代码，档位规则与 `channel/rate.py` 一致"
          "（升档越过 门限+迟滞，降档跌破 门限−迟滞）。", ""]
    if lt_rows:
        L += ["## 附：冻结轨迹 L(t) 复核", "",
              "L(t) 存储的 `cn0_db_hz` 已注入估计噪声，故其 `rate_bps` 中 "
              "2400 档的驻留含「噪声越限后滞环锁存」成分。以几何量重算"
              "干净 C/N0 得到对照：", "",
              "| 口径 | 400 | 600 | 1200 | 2400 | 档位切换 |",
              "|---|---:|---:|---:|---:|---:|"]
        for label, occ, nsw in lt_rows:
            L.append(f"| {label} | " + " | ".join(
                f"{occ[k]*100:.2f}%" for k in (400.0, 600.0, 1200.0, 2400.0))
                + f" | {nsw} |")
        L += ["", "含噪口径的 18.09% 乘以可用率 98.13% 即 17.76%，与论文表 3 的"
              "「2400 bps 驻留」一致——该格为含噪口径，几何口径下为 0。", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


def check_frozen_lt(link_cfg, rate_cfg, path: Path) -> list[tuple[str, dict, int]]:
    """在冻结轨迹 L(t) 上复算：含噪口径 vs 干净口径。

    L(t) 存的是**含噪** C/N0（估计噪声已注入），故其 ``rate_bps`` 里
    2400 档的驻留占比含"噪声越限后滞环锁存"成分。用几何量重算干净
    C/N0 即可得到对照。
    """
    z = np.load(path)
    el, rng_km = z["el_deg"], z["range_km"]
    clean = cn0_db_hz(rng_km, el, link_cfg, rng=None, noise_std_db=0.0)
    rows = []
    for label, c in (("含噪（L(t) 存储值）", z["cn0_db_hz"]), ("干净（仅几何）", clean)):
        r = select_rate(el, c, rate_cfg, hysteresis=True)
        rows.append((label, occupancy(r, rate_cfg.tiers_bps, 1.0),
                     count_switches(r)))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="2.4 kbps 档链路余量敏感性分析")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    geo, pcfg, link_cfg, rate_cfg = build_context()
    el, rng_km = geo["el_deg"], geo["range_km"]
    dt = float(np.median(np.diff(geo["t_rel_s"])))

    tiers, thr = rate_cfg.tiers_bps, rate_cfg.cn0_thresholds_db_hz
    thr_el = rate_cfg.el_thresholds_deg
    hd, hb = rate_cfg.hysteresis_deg, rate_cfg.hysteresis_db
    sigma = float(link_cfg.cn0_noise_std_db or 1.0)
    up_need = thr[-1] + hb

    cn0_clean = cn0_db_hz(rng_km, el, link_cfg, rng=None, noise_std_db=0.0)
    cn0_noisy = cn0_db_hz(rng_km, el, link_cfg,
                          rng=np.random.default_rng(pcfg.seed),
                          noise_std_db=sigma)
    peak = float(cn0_clean.max())
    cur_margin = peak - up_need

    print("=" * 74)
    print(f"过境 {geo['duration_s']:.1f} s｜采样 {1/dt:.0f} Hz｜"
          f"干净 C/N0 峰值 {peak:.2f} dBHz")
    print(f"最高档 2400 bps：门限 {thr[-1]:.1f} → 升档需 {up_need:.2f} dBHz，"
          f"净余量 {cur_margin:+.2f} dB（σ={sigma:.2f} dB）")
    print("=" * 74)

    # ① 噪声不创造容量
    print("\n【一】同一段几何，仅噪声有无之差")
    print(f"{'口径':<12}{'400':>8}{'600':>8}{'1200':>8}{'2400':>8}"
          f"{'≥1200':>9}{'切换':>7}")
    for label, cn0 in (("干净(仅几何)", cn0_clean), ("含噪 σ=%.1f" % sigma, cn0_noisy)):
        r = select_asym(el, cn0, tiers, thr_el, thr, hb, hb, hd, hd)
        occ = occupancy(r, tiers, dt)
        print(f"{label:<12}"
              + "".join(f"{occ[x]*100:>7.1f}%" for x in tiers)
              + f"{(occ[1200.] + occ[2400.]) * 100:>8.1f}%"
              + f"{count_switches(r):>7d}")
    print("  → 两行的 ≥1200 合计几乎相等：噪声只改标签，不产生容量。")

    # ② 四种处置
    print("\n【二】四种处置的后果（10 种子均值）")
    print(f"{'处置':<24}{'400':>8}{'600':>8}{'1200':>8}{'2400':>8}{'切换':>7}")
    cases = [
        ("现状：对称迟滞 1.5 dB", thr, hb, hb, 0.0),
        ("非对称：升档零余量", thr, 0.0, hb, 0.0),
        ("放宽门限 55→53.5", (45.0, 49.0, 52.0, 53.5), hb, hb, 0.0),
        ("抬 EIRP +1.5 dB", thr, hb, hb, 1.5),
    ]
    for name, thr_v, up_db, dn_db, delta in cases:
        acc = {k: [] for k in tiers}
        sw = []
        for s in range(10):
            cn = cn0_db_hz(rng_km, el, link_cfg,
                           rng=np.random.default_rng(5000 + s),
                           noise_std_db=sigma) + delta
            r = select_asym(el, cn, tiers, thr_el, thr_v, up_db, dn_db, hd, hd)
            occ = occupancy(r, tiers, dt)
            for k in tiers:
                acc[k].append(occ[k])
            sw.append(count_switches(r))
        print(f"{name:<24}"
              + "".join(f"{np.mean(acc[x])*100:>7.1f}%" for x in tiers)
              + f"{np.mean(sw):>7.1f}")

    # ③ EIRP 扫描
    rows = sweep_eirp(el, rng_km, link_cfg, rate_cfg, sigma)
    print("\n【三】EIRP 扫描：净余量 → 2400 档是否由几何决定")
    print(f"{'EIRP dBW':>9}{'净余量':>9}{'干净2400':>10}{'含噪2400':>10}{'切换':>7}")
    for r in rows:
        print(f"{r['eirp_dbw']:>9.2f}{r['margin_db']:>+9.2f}"
              f"{r['clean_2400']*100:>9.1f}%{r['noisy_2400']*100:>9.1f}%"
              f"{r['noisy_sw']:>7.1f}")
    print(f"\n  判据：净余量 < σ={sigma:.2f} dB 时占时比由判据写法与种子决定，"
          f"不可作结论；\n        ≥ σ 后才由几何决定（干净≈含噪）。")

    # ④ 冻结轨迹 L(t) 复核（论文表 3 的数据源）
    lt_path = ROOT / "result" / "tables" / "lt_va0a3a2763825.npz"
    lt_rows = None
    if lt_path.exists():
        print("\n【四】在冻结轨迹 L(t) 上复核（论文表 3 的数据源）")
        print(f"{'口径':<22}{'400':>8}{'600':>8}{'1200':>8}{'2400':>8}{'切换':>7}")
        lt_rows = check_frozen_lt(link_cfg, rate_cfg, lt_path)
        for label, occ, nsw in lt_rows:
            print(f"{label:<22}"
                  + "".join(f"{occ[x]*100:>7.2f}%" for x in tiers)
                  + f"{nsw:>7d}")
        print("  → L(t) 存储的 cn0 已含估计噪声，其 2400 占比与干净口径之差"
              "即锁存成分。")

    out_dir = Path(args.out)
    if not args.no_figure:
        fig_margin(rows, sigma, out_dir / "w2_tier_margin.png")
        print(f"\n图：{out_dir / 'w2_tier_margin.png'}")
    write_md(rows, sigma, cur_margin, geo,
             float(rate_cfg.el_thresholds_deg[0]),
             out_dir / "w2_tier_margin.md", lt_rows)
    print(f"表：{out_dir / 'w2_tier_margin.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
