"""W4.2 / 4.3 / 4.4 / 4.5：标定映射系数、验证、经验兜底、通导耦合与图表。

用法::

    python scripts/w4_fit.py

依赖 ``result/tables/w4_scan_summary.csv``（由 ``scripts/w4_scan.py`` 产出）。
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.shared import distortion_map as DM  # noqa: E402
from uavsc.ground.empirical_map import EmpiricalMap, compare  # noqa: E402
from uavsc.ground.gnss_coupling import (GnssCoupling,
                                        coupling_table,
                                        spatiotemporal_integrity_curve)  # noqa: E402
from uavsc.onboard.value_runtime import (WeightConfig,
                                         default_value_scale)  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
TAB = ROOT / "result" / "tables"
FIG = ROOT / "result" / "figures"
PARAMS = ROOT / "params"


def _read_csv(path):
    return list(csv.DictReader(Path(path).read_text(encoding="utf-8")
                               .splitlines()))


def main() -> int:
    summ = TAB / "w4_scan_summary.csv"
    if not summ.exists():
        print("缺少 w4_scan_summary.csv，请先运行 scripts/w4_scan.py")
        return 1
    rows = _read_csv(summ)

    # ---- 4.2 拟合 + 验证 -----------------------------------------------
    c = DM.fit_coefficients(rows)
    DM.save_coefficients(c, PARAMS / "w4_mapping.json")
    val = DM.validate(rows, c)
    print("=" * 70)
    print("W4.2 映射函数标定与验证（M2 验收：相对误差 ≤10%）")
    print("=" * 70)
    for k in ("command_success_rate", "report_interval_compliance"):
        print(f"  {k}: max_rel_err={val[k+'_max_rel_err']:.4f} "
              f"mean={val[k+'_mean_rel_err']:.4f} "
              f"≤10%? {val[k+'_within_10pct']}")
    print(f"  标定系数已存 params/w4_mapping.json")
    print(f"  M2 映射验证：{'通过' if val['pass'] else '未通过'}")

    # ---- 4.5 经验兜底 ---------------------------------------------------
    emp = EmpiricalMap.from_summary_csv(summ)
    emp.to_csv(TAB / "empirical_map.csv")
    comp = compare(emp, c)
    (TAB / "w4_map_compare.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print("\nW4.5 理论式 vs 经验式偏差：")
    for kind, d in comp.items():
        if isinstance(d, dict) and "max_abs_dev" in d:
            print(f"  {kind:>8s}: max={d['max_abs_dev']:.4f} "
                  f"mean={d['mean_abs_dev']:.4f}")

    # ---- 4.3 价值尺度 ---------------------------------------------------
    vs = default_value_scale(c)
    dim = vs.dimensional_check()
    sens = vs.weight_sensitivity()
    (TAB / "w4_value_scale_check.json").write_text(
        json.dumps({"dimension": dim, "sensitivity": sens},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print("\nW4.3 统一价值尺度量纲检查：")
    print(f"  全部 ∈[0,1]? {dim['all_values_in_range']}；"
          f"权重归一? {dim['weights_normalized']}")
    print(f"  权重 ±50% 最大偏移 {sens['max_abs_dev']:.4f}（稳健? {sens['robust']}）")

    # ---- 4.4 通导耦合 ---------------------------------------------------
    g = GnssCoupling()
    k = g.coupling_coefficients()
    rows_c = coupling_table()
    with (TAB / "gnss_coupling.csv").open("w", newline="",
                                          encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_c[0].keys()))
        w.writeheader(); w.writerows(rows_c)
    (TAB / "gnss_coupling_coeff.json").write_text(
        json.dumps(k, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nW4.4 通导耦合系数：")
    for kk, vv in k.items():
        print(f"  {kk} = {vv:.3e}")

    _figures(rows, c, vs, g)
    print(f"\n[ok] 图表 {FIG}/w4_01…w4_04*.png")
    return 0


# --------------------------------------------------------------------------
def _figures(rows, c, vs, g):
    FIG.mkdir(parents=True, exist_ok=True)

    def pts(kind, key):
        r = [x for x in rows if x["distortion"] == kind]
        col = f"{key}_avg" if f"{key}_avg" in r[0] else f"{key}_mean"
        return ([float(x["value"]) for x in r],
                [float(x[col]) for x in r])

    # w4_01 四个映射族
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    x, y = pts("loss", "report_interval_compliance")
    xx = np.linspace(0, 0.3, 100)
    ax[0, 0].plot(x, y, "o", color="#185FA5", label="实测")
    ax[0, 0].plot(xx, [DM.regulatory_compliance(v, c) for v in xx], "-",
                  color="#A32D2D", label="拟合")
    ax[0, 0].set_title("Δ_s：丢包 → 报送达标率"); ax[0, 0].set_xlabel("丢包率")
    ax[0, 0].legend(fontsize=8)

    x, y = pts("quant", "command_success_rate")
    xx = np.linspace(3, 16, 200)
    ax[0, 1].plot(x, y, "o", color="#185FA5", label="实测")
    ax[0, 1].plot(xx, [DM.command_success(quant_bits=v, c=c) for v in xx], "-",
                  color="#A32D2D", label="拟合")
    ax[0, 1].set_title("P_e^c：量化位宽 → 指令成功率")
    ax[0, 1].set_xlabel("量化位宽 / bit"); ax[0, 1].legend(fontsize=8)

    x, y = pts("latency", "closed_loop_period_ms_mean")
    xx = np.linspace(100, 2000, 100)
    ax[1, 0].plot(x, np.array(y) / 1e3, "o", color="#185FA5", label="实测")
    ax[1, 0].plot(xx, [DM.loop_period_ms(v, c) / 1e3 for v in xx], "-",
                  color="#A32D2D", label="拟合")
    ax[1, 0].set_title("T_rec：时延 → 闭环周期")
    ax[1, 0].set_xlabel("注入时延 / ms"); ax[1, 0].set_ylabel("周期 / s")
    ax[1, 0].legend(fontsize=8)

    x, y = pts("offset", "command_success_rate")
    xx = np.linspace(0, 500, 200)
    ax[1, 1].plot(x, y, "o", color="#185FA5", label="实测")
    ax[1, 1].plot(xx, [DM.command_success(offset_m=v, c=c) for v in xx], "-",
                  color="#A32D2D", label="拟合")
    ax[1, 1].set_title("D_task：语义改写幅度 → 指令成功率")
    ax[1, 1].set_xlabel("航点偏移 / m"); ax[1, 1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "w4_01_mapping_families.png", dpi=130)
    plt.close(fig)

    # w4_02 价值尺度
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    xr = np.linspace(0, 0.3, 100)
    ax[0].plot(xr, [vs.v_c(loss_prob=v) for v in xr], label="v_c 指令")
    ax[0].plot(xr, [vs.v_s(loss_prob=v) for v in xr], label="v_s 监管")
    ax[0].plot(xr, [vs.v_t() for _ in xr], "--", label="v_t 平台(不受丢包)")
    ax[0].set_xlabel("丢包率"); ax[0].set_ylabel("价值 v_k"); ax[0].set_ylim(0, 1.02)
    ax[0].set_title("统一价值尺度 v_k(ρ)"); ax[0].legend(fontsize=8)
    for w in (WeightConfig(0.4, 0.4, 0.2), WeightConfig(0.6, 0.3, 0.1),
              WeightConfig(0.3, 0.5, 0.2)):
        ax[1].plot(xr, [vs.total(loss_prob=v, weights=w) for v in xr],
                   label=f"w=({w.w_c},{w.w_s},{w.w_t})")
    ax[1].set_xlabel("丢包率"); ax[1].set_ylabel("总价值"); ax[1].set_ylim(0, 1.02)
    ax[1].set_title("权重敏感性"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "w4_02_value_scale.png", dpi=130)
    plt.close(fig)

    # w4_03 通导耦合
    fig, ax = plt.subplots(figsize=(8, 4.8))
    pos = np.linspace(0, 12, 120)
    for tms, lab in ((0.0, "授时达标"), (1e6, "授时 1ms"),
                     (1e7, "授时 10ms")):
        curve = spatiotemporal_integrity_curve(pos, tms)
        ax.plot([c_["pos_err_m"] for c_ in curve],
                [c_["integrity"] for c_ in curve], label=lab)
    ax.axvline(5.0, color="#888780", ls=":", lw=1)
    ax.text(5.2, 0.85, "位置阈值 5 m", fontsize=8, color="#5F5E5A")
    ax.set_xlabel("定位误差 / m"); ax.set_ylabel("时空基准完好性")
    ax.set_title("通导耦合：位置/授时退化 → 合规翻转"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "w4_03_gnss_coupling.png", dpi=130)
    plt.close(fig)

    # w4_04 理论 vs 经验
    fig, ax = plt.subplots(figsize=(8, 4.5))
    kinds = ["loss", "quant", "latency", "offset"]
    maxdev, meandev = [], []
    import json as _json
    comp = _json.loads((TAB / "w4_map_compare.json").read_text(encoding="utf-8"))
    for k in kinds:
        maxdev.append(comp[k]["max_abs_dev"]); meandev.append(comp[k]["mean_abs_dev"])
    xi = np.arange(len(kinds))
    ax.bar(xi - 0.2, maxdev, 0.4, label="最大绝对偏差", color="#185FA5")
    ax.bar(xi + 0.2, meandev, 0.4, label="平均绝对偏差", color="#F0997B")
    ax.axhline(0.10, color="#A32D2D", ls="--", lw=1, label="M2 阈值 10%")
    ax.set_xticks(xi); ax.set_xticklabels(kinds)
    ax.set_ylabel("偏差"); ax.set_title("理论式 vs 经验式（标定范围内）")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "w4_04_theory_vs_empirical.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
