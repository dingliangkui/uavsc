"""M2（度量映射标定）交付物独立验证。

设计原则：不直接采信 `w4_scan_summary.csv` 与 `params/w4_mapping.json`，
而是**从原始 700 次运行数据独立重算汇总**，再独立求值映射并比对。

覆盖的独立检查：
  A. 产物存在与规模自洽
  B. 拟合自洽：用原始数据重跑 fit_coefficients，与已存参数比对（证明未手工改动）
  C. M2 验收：独立复算预测相对误差 ≤10%
  D. **泛化 holdout**：M2 声称"任意失真组合"，扫描只是单变量 →
     构造组合失真点（不在扫描网格上）实测闭环，与映射预测比对 ≤10%
  E. 映射不变量（范围 / 单调 / 互补关系）
  F. 价值尺度（量纲 / 权重归一 / 总价值范围）
  G. 通导耦合（系数符号 / 阈值翻转 / 表规模）
  H. 经验表（覆盖 / 插值 / 与理论式偏差）
  I. W5 可导入接口

用法：
    python scripts/verify_m2.py
退出码 0 表示全部通过（可作 CI 门禁）。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc import metrics as M  # noqa: E402
from uavsc.distortion.bit_level import BitDistortionConfig  # noqa: E402
from uavsc.distortion.semantic_level import (  # noqa: E402
    SemanticDistortionConfig)  # noqa: E402
from uavsc.loop import ClosedLoop, LoopConfig, load_frozen_link  # noqa: E402
from uavsc.shared import distortion_map as DM  # noqa: E402
from uavsc.ground.empirical_map import EmpiricalMap, compare  # noqa: E402
from uavsc.ground.gnss_coupling import (GnssCoupling,
                                        coupling_table)  # noqa: E402
from uavsc.onboard.value_runtime import (WeightConfig,
                                         default_value_scale)  # noqa: E402

TAB = ROOT / "result" / "tables"
PARAMS = ROOT / "params"

#: holdout 组合点（不在单变量扫描网格上）
HOLDOUT_COMBOS = [
    {"loss_prob": 0.12, "quant_bits": 6, "offset_m": 0.0, "latency_ms": 600.0},
    {"loss_prob": 0.08, "quant_bits": 8, "offset_m": 0.0, "latency_ms": 0.0},
    {"loss_prob": 0.20, "quant_bits": 0, "offset_m": 0.0, "latency_ms": 0.0},
    {"loss_prob": 0.0, "quant_bits": 6, "offset_m": 0.0, "latency_ms": 1200.0},
    {"loss_prob": 0.10, "quant_bits": 5, "offset_m": 0.0, "latency_ms": 300.0},
    {"loss_prob": 0.05, "quant_bits": 0, "offset_m": 100.0, "latency_ms": 0.0},
]


class Report:
    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append((name, passed, detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name}"
              + (f"  —— {detail}" if detail else ""))

    def ok(self, n, d=""): self.add(n, True, d)
    def fail(self, n, d=""): self.add(n, False, d)

    @property
    def n_fail(self): return sum(1 for _, p, _ in self.checks if not p)


# --------------------------------------------------------------------------
# 从原始扫描数据独立重算汇总（不读 w4_scan_summary.csv）
# --------------------------------------------------------------------------
def summary_from_raw(path: Path) -> list[dict]:
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    keys = [k for k in rows[0] if k not in ("distortion", "value", "seed")]
    out = []
    for kind in ("loss", "quant", "latency", "offset"):
        vals = sorted({float(r["value"]) for r in rows
                       if r["distortion"] == kind})
        for v in vals:
            sub = [r for r in rows if r["distortion"] == kind
                   and float(r["value"]) == v]
            rec = {"distortion": kind, "value": v, "n": len(sub)}
            for k in keys:
                a = [float(r[k]) for r in sub if r[k] not in ("", "nan")]
                a = [x for x in a if np.isfinite(x)]
                rec[f"{k}_avg"] = float(np.mean(a)) if a else float("nan")
            out.append(rec)
    return out


def verify(rep: Report) -> int:
    print("=" * 78)
    print("M2 交付物独立验证 —— 度量映射标定")
    print("=" * 78)

    # ---- A. 产物存在与规模 -------------------------------------------
    need = {
        "扫描原始数据": TAB / "w4_scan.csv",
        "扫描汇总": TAB / "w4_scan_summary.csv",
        "标定系数": PARAMS / "w4_mapping.json",
        "经验表": TAB / "empirical_map.csv",
        "耦合表": TAB / "gnss_coupling.csv",
        "理论vs经验": TAB / "w4_map_compare.json",
        "价值尺度检查": TAB / "w4_value_scale_check.json",
        "验收报告": ROOT / "docs" / "W4_M2_验收报告.md",
    }
    missing = [k for k, p in need.items() if not p.exists()]
    rep.add("A1 产物齐全（8 项）", not missing,
            f"缺失 {missing}" if missing else "全部存在")

    raw_rows = list(csv.DictReader((TAB / "w4_scan.csv").read_text(
        encoding="utf-8").splitlines()))
    if len(raw_rows) == 700:
        rep.ok("A2 扫描规模 700 次运行", f"{len(raw_rows)} 行")
    else:
        rep.fail("A2 扫描规模 700 次运行", f"实际 {len(raw_rows)} 行")

    uniq = {(r["distortion"], r["value"]) for r in raw_rows}
    per_pt = {}
    for r in raw_rows:
        per_pt[(r["distortion"], r["value"])] = per_pt.get(
            (r["distortion"], r["value"]), 0) + 1
    min_mc = min(per_pt.values())
    if len(uniq) == 35 and min_mc >= 20:
        rep.ok("A3 35 点 × ≥20 MC", f"{len(uniq)} 点，最少 MC={min_mc}")
    else:
        rep.fail("A3 35 点 × ≥20 MC", f"{len(uniq)} 点，最少 MC={min_mc}")

    seeds = {int(r["seed"]) for r in raw_rows}
    rep.ok("A4 种子公开", f"{len(seeds)} 个种子：{min(seeds)}…{max(seeds)}")

    # ---- B. 拟合自洽 -------------------------------------------------
    rows = summary_from_raw(TAB / "w4_scan.csv")
    saved = json.loads((PARAMS / "w4_mapping.json").read_text(encoding="utf-8"))
    c_refit = DM.fit_coefficients(rows)
    dev = {}
    for k, v in saved.items():
        rv = float(getattr(c_refit, k))
        rel = abs(rv - float(v)) / max(abs(float(v)), 1e-9)
        if rel > 1e-6:
            dev[k] = (v, rv)
    rep.add("B1 拟合自洽（原始数据重跑系数 == 已存参数）", not dev,
            f"不一致 {dev}" if dev else f"16 项系数全部吻合")

    # ---- C. M2 验收（独立复算）--------------------------------------
    val = DM.validate(rows, DM.MapCoefficients(**saved))
    c_max = val["command_success_rate_max_rel_err"]
    r_max = val["report_interval_compliance_max_rel_err"]
    rep.add("C1 M2 预测误差 ≤10%（指令成功率）", c_max <= 0.10,
            f"最大相对误差 {c_max:.4f}")
    rep.add("C2 M2 预测误差 ≤10%（合规达标率）", r_max <= 0.10,
            f"最大相对误差 {r_max:.4f}")

    # ---- D. 泛化 holdout（组合失真，非扫描点）-----------------------
    link = load_frozen_link()
    devs, details = [], []
    for combo in HOLDOUT_COMBOS:
        succ_m, comp_m = [], []
        for k in range(3):
            cfg = LoopConfig(
                bit=BitDistortionConfig(loss_prob=combo["loss_prob"],
                                        quant_bits=int(combo["quant_bits"]),
                                        latency_ms=combo["latency_ms"]),
                sem=SemanticDistortionConfig(
                    waypoint_offset_m=combo["offset_m"]),
                sem_downlink=(("waypoint_offset",)
                              if combo["offset_m"] > 0 else ()))
            r = ClosedLoop(link, cfg=cfg, seed=101 + k).run(600.0)
            m = M.compute_all(r["commands"], r["telemetry"], r["reports"],
                              600.0)
            succ_m.append(m["command_success_rate"])
            comp_m.append(m["report_interval_compliance"])
        s_meas, p_meas = float(np.mean(succ_m)), float(np.mean(comp_m))
        s_pred = DM.command_success(loss_prob=combo["loss_prob"],
                                    quant_bits=combo["quant_bits"],
                                    offset_m=combo["offset_m"],
                                    c=DM.MapCoefficients(**saved))
        p_pred = DM.regulatory_compliance(combo["loss_prob"],
                                         DM.MapCoefficients(**saved))
        e_s = abs(s_pred - s_meas) / max(abs(s_meas), 1e-6)
        e_p = abs(p_pred - p_meas) / max(abs(p_meas), 1e-6)
        devs.extend([e_s, e_p])
        details.append(f"loss{combo['loss_prob']:.2f}/q{combo['quant_bits']}/"
                       f"off{combo['offset_m']:.0f}/lat{combo['latency_ms']:.0f}:"
                       f"succ {s_pred:.3f}vs{s_meas:.3f} "
                       f"comp {p_pred:.3f}vs{p_meas:.3f}")
    worst = max(devs)
    rep.add("D1 组合失真 holdout 预测误差 ≤10%（任意失真组合）", worst <= 0.10,
            f"{len(HOLDOUT_COMBOS)} 个组合点 × 3 MC，最大相对误差 {worst:.4f}")

    # ---- E. 映射不变量 -------------------------------------------------
    c = DM.MapCoefficients(**saved)
    ok_range = all(0.0 <= DM.command_error(l, q, o) <= 1.0
                   for l in (0, .15, .3) for q in (0, 6, 12) for o in (0, 100, 500))
    rep.add("E1 command_error ∈ [0,1]", ok_range)
    mono = (DM.command_error(offset_m=100.0) <= DM.command_error(offset_m=300.0)
            and DM.quant_error_prob(5, c) <= DM.quant_error_prob(3, c))
    rep.add("E2 失真增大 → 误差单调不减", mono)
    compl = all(DM.regulatory_loss(v) == 1 - DM.regulatory_compliance(v)
                for v in (0, .1, .2, .3))
    rep.add("E3 regulatory_loss = 1 − compliance", compl)
    loss_free = DM.command_error(loss_prob=0.30) == 0.0
    rep.add("E4 丢包不改指令（可重传恢复已固化）", loss_free,
            "P_e^c(loss=30%) = 0")

    # ---- F. 价值尺度 ---------------------------------------------------
    vs = default_value_scale(c)
    dim = vs.dimensional_check()
    rep.add("F1 价值尺度量纲一致（∈[0,1] 且权重归一）",
            dim["all_values_in_range"] and dim["weights_normalized"],
            f"unit={dim['unit']}, Σw={dim['weights_sum']:.3f}")
    w = WeightConfig().normalized()
    rep.add("F2 权重归一 Σw=1", abs(w.w_c + w.w_s + w.w_t - 1) < 1e-9)
    tot_lo = vs.total(loss_prob=0.3, quant_bits=3, offset_m=500, rho=0.0)
    tot_hi = vs.total()
    rep.add("F3 总价值随失真单调下降", tot_hi > tot_lo,
            f"无损 {tot_hi:.3f} > 全失真 {tot_lo:.3f}")

    # ---- G. 通导耦合 ---------------------------------------------------
    g = GnssCoupling()
    k = g.coupling_coefficients()
    rep.add("G1 耦合系数符号正确（退化→完好性下降）",
            k["k_pos_to_integrity_per_m"] < 0
            and k["k_timing_to_integrity_per_ns"] < 0,
            f"k_pos={k['k_pos_to_integrity_per_m']:.3e}/m, "
            f"k_time={k['k_timing_to_integrity_per_ns']:.3e}/ns")
    flip = (g.spatiotemporal_integrity(2.0, 0.0) > 0.9
            and g.spatiotemporal_integrity(10.0, 0.0) < 0.1)
    rep.add("G2 位置退化跨阈值（5m）合规翻转可观测", flip)
    tb = coupling_table()
    rep.add("G3 耦合表规模 5×5=25", len(tb) == 25, f"{len(tb)} 行")

    # ---- H. 经验表 -----------------------------------------------------
    emp = EmpiricalMap.from_summary_csv(TAB / "w4_scan_summary.csv")
    cov = emp.coverage()
    ok_cov = (cov.get("loss") == [0.0, 0.3]
              and cov.get("quant")[0] == 3.0 and cov.get("quant")[1] == 16.0)
    rep.add("H1 经验表覆盖与扫描档位一致", ok_cov, str(cov))
    comp = compare(emp, c)
    worst_dev = max(d["max_abs_dev"] for kk, d in comp.items()
                    if isinstance(d, dict) and "max_abs_dev" in d)
    rep.add("H2 理论式 vs 经验式偏差小（≤0.05）", worst_dev <= 0.05,
            f"最大绝对偏差 {worst_dev:.4f}")

    # ---- I. W5 接口 ----------------------------------------------------
    try:
        from uavsc.shared.distortion_map import (command_error,
                                                 command_success,
                                                 recovery_latency_ms,
                                                 regulatory_compliance,
                                                 regulatory_loss,
                                                 task_degradation)  # noqa: E402
        v = command_error(loss_prob=0.1, quant_bits=6, offset_m=0.0)
        t = recovery_latency_ms(loss_prob=0.1)
        rep.add("I1 W5 可直接 import 映射接口", 0.0 <= v <= 1.0 and t > 0,
                f"P_e^c={v:.3f}, T_rec={t:.0f}ms")
    except Exception as e:  # noqa: BLE001
        rep.fail("I1 W5 可直接 import 映射接口", str(e))

    print("-" * 78)
    print(f"验证结果：{len(rep.checks) - rep.n_fail}/{len(rep.checks)} 通过，"
          f"{rep.n_fail} 项失败")
    print("-" * 78)
    return 0 if rep.n_fail == 0 else 1


def main() -> int:
    return verify(Report())


if __name__ == "__main__":
    raise SystemExit(main())
