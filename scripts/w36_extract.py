"""W3.6 端侧语义提炼模块 —— 演示 + 图表 + 一致性校验。

用法::

    python scripts/w36_extract.py

产出
----
``result/tables/w36_phi_profile.csv``   φ 剖面（位宽/层数/码率/算力/报文位数）
``result/tables/w36_consistency.json``  与 W5 的 φ 语义一致性校验结果
``result/figures/w36_01_phi_profile.png``  φ 参数化剖面图
``result/figures/w36_02_layer_ladder.png`` 语义分层阶梯图
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 中文字体（避免图中汉字变豆腐块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.hypotheses import PHI_OPERATING  # noqa: E402
from uavsc.onboard import MultiSourceState, SemanticExtractor  # noqa: E402

#: 最小工作点：依据 W5 w5_opt.yaml 的硬下界（C1/C3），单一源见 PHI_OPERATING
PHI_MIN = PHI_OPERATING


def sample_state() -> MultiSourceState:
    """一个典型巡航态多源快照。"""
    return MultiSourceState.from_autopilot({
        "t": 10.0, "lat": 38.99, "lon": 116.0, "alt_m": 120.0,
        "v_n": 5.0, "v_e": 3.0, "v_d": -0.2, "roll": 1.0, "pitch": 2.0,
        "yaw": 45.0, "battery_pct": 90.0, "estimator_conf": 0.98,
        "sensor_ok": 1, "power_ok": 1, "link_status": 1, "landed": 0,
        "armed": 1, "mode": "AUTO"})


def profile(ex: SemanticExtractor) -> list[dict]:
    grid = np.linspace(0.0, 1.0, 41)
    rows = []
    for phi in grid:
        p = float(phi)
        rows.append({
            "phi": round(p, 4),
            "quant_bits": round(ex.phi_to_bits(p), 3),
            "s_bits": ex.quantized_bits("s", p),
            "t_bits": ex.quantized_bits("t", p),
            "uplink_bits": ex.quantized_bits("s", p) + ex.quantized_bits("t", p),
            "s_layers": len(ex.active_layers("s", p)),
            "t_layers": len(ex.active_layers("t", p)),
            "s_rate_bps": round(ex.rate_bps("s", p), 2),
            "t_rate_bps": round(ex.rate_bps("t", p), 2),
            "s_cost_tops": round(ex.cost_tops("s", p), 4),
            "t_cost_tops": round(ex.cost_tops("t", p), 4),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fig_profile(rows: list[dict], ex: SemanticExtractor, path: Path) -> None:
    phi = np.array([r["phi"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.plot(phi, [r["s_bits"] for r in rows], "-o", ms=3, label="s 监管报送")
    ax.plot(phi, [r["t_bits"] for r in rows], "-s", ms=3, label="t 平台健康")
    ax.plot(phi, [r["uplink_bits"] for r in rows], "-^", ms=3, label="s + t 合计")
    ax.axhspan(64, 2048, color="0.85", alpha=0.45, zorder=0)
    ax.text(0.05, 1200, "百比特级语义报文带 [64, 2048] bit", fontsize=8, color="0.3")
    ax.set_xlabel("保真度 φ / 冗余率 ρ")
    ax.set_ylabel("报文净荷 (bit)")
    ax.set_title("(a) 提炼后报文位数随 φ")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(phi, [r["s_rate_bps"] for r in rows], "-o", ms=3, label="b_s(φ)")
    ax.plot(phi, [r["t_rate_bps"] for r in rows], "-s", ms=3, label="b_t(φ)")
    for k, (clr, lab) in zip(("c", "s", "t"),
                             (("tab:red", "φ_c^min (C1)"),
                              ("tab:orange", "φ_s^min (C3)"),
                              ("tab:green", "φ_t^min"))):
        ax.axvline(PHI_MIN[k], color=clr, ls="--", lw=1, alpha=0.8, label=lab)
    ax.set_xlabel("保真度 φ")
    ax.set_ylabel("码率 b_k(φ)  bps")
    ax.set_title("(b) 码率线性 b_k = b_s2·φ 与硬下界")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(phi, [r["s_cost_tops"] for r in rows], "-o", ms=3, label="s")
    ax.plot(phi, [r["t_cost_tops"] for r in rows], "-s", ms=3, label="t")
    for tops, ls in zip((1.0, 1.5, 2.0), (":", "--", "-.")):
        ax.axhline(tops, color="0.5", ls=ls, lw=1)
        ax.text(0.02, tops + 0.02, f"{tops:.1f} TOPS", fontsize=7, color="0.4")
    ax.set_xlabel("保真度 φ")
    ax.set_ylabel("算力代价 C_k(φ)  TOPS")
    ax.set_title("(c) 端侧算力代价（约束 C6）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(phi, [r["quant_bits"] for r in rows], "-", color="tab:purple")
    for x in (0.0, 0.277, 0.5, 0.92, 1.0):
        ax.axvline(x, color="0.7", ls=":", lw=0.8)
    ax.set_xlabel("保真度 φ")
    ax.set_ylabel("量化位宽 bits(φ)")
    ax.set_title("(d) φ → 定宽量化位宽 3 + 13·φ（与 W5 一致）")
    ax.grid(alpha=0.3)

    fig.suptitle("W3.6 端侧语义提炼：φ/ρ 参数化剖面（与 W5 opt.formulation 逐点一致）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_ladder(rows: list[dict], ex: SemanticExtractor, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, cls in zip(axes, ("s", "t")):
        code = ex.code[cls]
        layers = code.layers()
        phi = np.array([r["phi"] for r in rows])
        for i, ly in enumerate(layers):
            thr = ex.layer_thresholds[ly]
            fields = [f.name for f in code.fields if f.layer == ly]
            bits = sum(f.bits for f in code.fields if f.layer == ly)
            active = phi >= thr - 1e-12
            ax.fill_between(phi, i, i + 0.9, where=active, color="tab:green",
                            alpha=0.55, step="post")
            ax.fill_between(phi, i, i + 0.9, where=~active, color="0.85",
                            alpha=0.6, step="post")
            ax.text(0.02, i + 0.45, f"{ly} ({bits} bit): {', '.join(fields)}",
                    fontsize=7, va="center")
            ax.axvline(thr, color="tab:red", ls="--", lw=0.9, alpha=0.7)
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.2, len(layers) + 0.2)
        ax.set_xlabel("保真度 φ")
        ax.set_title(f"[{cls}] {'监管报送' if cls == 's' else '平台健康'}：语义分层阶梯")
    fig.suptitle("W3.6 渐进语义编码：φ 越高纳入的语义层越多（绿=纳入）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    out_t = ROOT / "result" / "tables"
    out_f = ROOT / "result" / "figures"
    out_f.mkdir(parents=True, exist_ok=True)

    ex = SemanticExtractor()
    print(ex.describe())

    cons = ex.verify_consistency()
    (out_t / "w36_consistency.json").write_text(
        json.dumps(cons, ensure_ascii=False, indent=2), encoding="utf-8")
    print("一致性校验:", cons["pass"], cons)

    anchors = ex.verify_phi_anchors()
    out_t.mkdir(parents=True, exist_ok=True)
    (out_t / "w36_phi_anchors.json").write_text(
        json.dumps(anchors, ensure_ascii=False, indent=2), encoding="utf-8")
    print("W5 φ 下界自洽:", anchors["pass"], anchors)

    rows = profile(ex)
    write_csv(out_t / "w36_phi_profile.csv", rows)
    fig_profile(rows, ex, out_f / "w36_01_phi_profile.png")
    fig_ladder(rows, ex, out_f / "w36_02_layer_ladder.png")

    # 关键锚点回显（供报告取用）
    st = sample_state()
    for phi in (0.0, 0.277, 0.5, 0.92, 1.0):
        msg = ex.extract("s", phi, st, 0.0, 1)
        print(f"  φ={phi:5.3f}  s 报文 {len(msg.fields):2d} 字段 / "
              f"{ex.quantized_bits('s', phi):3d} bit / "
              f"{ex.rate_bps('s', phi):6.1f} bps / "
              f"{ex.cost_tops('s', phi):.3f} TOPS")
    phi_tag = f"φ=({PHI_MIN['c']},{PHI_MIN['s']},{PHI_MIN['t']})"
    print(f"合计算力（{phi_tag} 最小工作点）=",
          round(ex.total_cost_tops(PHI_MIN), 3), "TOPS")
    print("s+t @φ=1 =", ex.quantized_bits("s", 1.0) + ex.quantized_bits("t", 1.0),
          "bit（百比特级）")
    print("图:", out_f / "w36_01_phi_profile.png",
          out_f / "w36_02_layer_ladder.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
