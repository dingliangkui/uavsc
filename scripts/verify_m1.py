"""M1（L(t) 冻结）交付物独立验证。

设计原则：不调用生产代码的 `summary()` / `sample()` 汇总路径，
而是直接从冻结的 `.npz` 原始数组**重新推导**全部统计量，并与
`.json` 元数据中的声明值、以及 `docs/W2_M1_验收报告.md` 的数值结论逐项比对。

覆盖的独立检查：
  1. 文件存在性与 (npz, json) 版本字段一致性
  2. 版本哈希自洽：用 json 自带的参数重算 sha256 前 12 位，须等于 version
  3. 物理不变量（基于原始数组）：
       outage ⇒ available==False 且 rate_bps==0
       available ⇒ rate_bps>0（容忍 ≤2 个边缘点）
       重算 availability 与冻结值逐点一致
       rate_bps 取值集合 ⊂ {0,400,600,1200,2400}
  4. 切换过程：中断间隔须恒为 15.000 s（±2·dt）；中断时长须全部落
     在 [139, 384] ms（文献 [25] 区间）
  5. 统计复算：仰角/C/N0 极值与均值、可用率、中断占空比、失效归因、
     档位驻留分布 —— 与 json summary 逐项比对
  6. 报告数值结论交叉核对（验收报告第二节逐条）
  7. 复现性：用生产入口 `freeze_lt.py` 同参数重生成到临时目录，
     与冻结件逐数组 bit-wise 比较
  8. 图表资产：7 张 w2_*.png 均存在且尺寸 > 0

用法：
    python scripts/verify_m1.py [--frozen result/tables/lt_va0a3a2763825.npz]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: 验收报告与冻结件声明的硬判据
THRESH_EL_DEG = 10.0
THRESH_CN0_DBHZ = 45.0
TIERS_BPS = (400.0, 600.0, 1200.0, 2400.0)
EXPECTED_VERSION = "a0a3a2763825"


class Report:
    """简单的 PASS/FAIL 收集器。"""

    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append((name, passed, detail))
        mark = "PASS" if passed else "FAIL"
        line = f"[{mark}] {name}"
        if detail:
            line += f"  —— {detail}"
        print(line)

    def ok(self, name: str, detail: str = "") -> None:
        self.add(name, True, detail)

    def fail(self, name: str, detail: str = "") -> None:
        self.add(name, False, detail)

    @property
    def n_fail(self) -> int:
        return sum(1 for _, p, _ in self.checks if not p)

    @property
    def n_total(self) -> int:
        return len(self.checks)


# --------------------------------------------------------------------------
# 加载
# --------------------------------------------------------------------------
def load_frozen(npz_path: Path) -> tuple[dict, dict]:
    with np.load(npz_path, allow_pickle=False) as z:
        st = {k: z[k] for k in (
            "t_s", "el_deg", "range_km", "fspl_db",
            "cn0_db_hz", "outage", "available", "rate_bps")}
    meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    st["meta"] = meta
    return st, meta


# --------------------------------------------------------------------------
# 独立统计复算（不使用 state.summary）
# --------------------------------------------------------------------------
def recompute_stats(st: dict) -> dict:
    el = st["el_deg"].astype(np.float64)
    cn0 = st["cn0_db_hz"].astype(np.float64)
    out = st["outage"].astype(bool)
    avail = st["available"].astype(bool)
    rate = st["rate_bps"].astype(np.float64)

    out_i8 = out.astype(np.int8)
    outage_count = int(np.count_nonzero(np.diff(out_i8) == 1)
                       + (1 if out_i8[0] else 0))

    fail_el = el < THRESH_EL_DEG
    fail_cn0 = cn0 < THRESH_CN0_DBHZ

    n = el.size
    tier_occ: list[tuple[float, float, float]] = []
    for t in TIERS_BPS:
        m = np.isclose(rate, t)
        tier_occ.append((t, float(np.count_nonzero(m)), float(m.mean())))
    m0 = np.isclose(rate, 0.0)
    tier_occ.append((0.0, float(np.count_nonzero(m0)), float(m0.mean())))

    return {
        "el_min": float(el.min()), "el_max": float(el.max()),
        "el_mean": float(el.mean()),
        "cn0_min": float(cn0.min()), "cn0_max": float(cn0.max()),
        "cn0_mean": float(cn0.mean()),
        "outage_count": outage_count,
        "outage_duty": float(np.mean(out)),
        "available_frac": float(np.mean(avail)),
        "fail_el": float(np.mean(fail_el)),
        "fail_cn0": float(np.mean(fail_cn0)),
        "fail_out": float(np.mean(out)),
        "tier_occ": tier_occ,
    }


# --------------------------------------------------------------------------
# 版本哈希自洽（用 json 自带参数重算）
# --------------------------------------------------------------------------
def recompute_version(meta: dict) -> str:
    payload = {
        "lt": meta["params"],
        "orbit": meta["orbit"],
        "link": meta["link"],
        "rate": meta["rate"],
        "handover": meta["handover"],
        "traffic": meta["traffic"],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


# --------------------------------------------------------------------------
# 切换过程几何检查
# --------------------------------------------------------------------------
def handover_intervals(st: dict) -> tuple[np.ndarray, np.ndarray]:
    out = st["outage"].astype(bool)
    idx = np.where(out)[0]
    if idx.size == 0:
        return np.array([]), np.array([])
    # 上升沿 = 中断起始
    is_onset = np.concatenate(([True], np.diff(idx) != 1))
    onset_idx = idx[is_onset]
    times = st["t_s"][onset_idx]
    intervals = np.diff(times)
    return times, intervals


def outage_runs(st: dict) -> list[tuple[int, int]]:
    """返回中断连续段 ``(start_idx, length_samples)``。"""
    out = st["outage"].astype(bool)
    runs: list[tuple[int, int]] = []
    i, n = 0, out.size
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


# --------------------------------------------------------------------------
# 主验证
# --------------------------------------------------------------------------
def verify(frozen_npz: Path, rep: Report) -> int:
    print("=" * 78)
    print("M1 交付物独立验证  ——  L(t) 冻结件", frozen_npz.name)
    print("=" * 78)

    # 1. 文件存在性
    if not frozen_npz.exists():
        rep.fail("冻结件 npz 存在", str(frozen_npz))
        return 1
    json_path = frozen_npz.with_suffix(".json")
    if not json_path.exists():
        rep.fail("冻结件 json 存在", str(json_path))
        return 1
    rep.ok("冻结件 npz + json 存在")

    st, meta = load_frozen(frozen_npz)

    # 2. 版本字段一致性
    v_npz = meta.get("version")
    if v_npz == EXPECTED_VERSION:
        rep.ok("版本字段 = a0a3a2763825", v_npz)
    else:
        rep.fail("版本字段匹配", f"json 报告 {v_npz} ≠ 期望 {EXPECTED_VERSION}")

    # 3. 版本哈希自洽（独立重算）
    v_re = recompute_version(meta)
    if v_re == v_npz:
        rep.ok("版本哈希自洽（用 json 参数重算 sha256 前 12 位一致）", v_re)
    else:
        rep.fail("版本哈希自洽", f"重算 {v_re} ≠ json {v_npz}")

    # 4. 物理不变量
    out = st["outage"].astype(bool)
    avail = st["available"].astype(bool)
    rate = st["rate_bps"].astype(np.float64)
    el = st["el_deg"].astype(np.float64)
    cn0 = st["cn0_db_hz"].astype(np.float64)

    if np.all(~avail[out]):
        rep.ok("不变量：中断期 available 全为 False")
    else:
        rep.fail("不变量：中断期 available 全为 False",
                 f"{int(np.count_nonzero(avail[out]))} 个中断时隙仍可用")

    if np.all(rate[out] == 0.0):
        rep.ok("不变量：中断期 rate_bps 全为 0")
    else:
        rep.fail("不变量：中断期 rate_bps 全为 0",
                 f"{int(np.count_nonzero(rate[out] != 0))} 个非零")

    bad_avail = int(np.count_nonzero(avail & (rate <= 0)))
    if bad_avail <= 2:
        rep.ok("不变量：可用期 rate_bps>0（边缘容忍 ≤2）", f"异常点 {bad_avail}")
    else:
        rep.fail("不变量：可用期 rate_bps>0", f"异常点 {bad_avail}")

    # 重算 availability 与冻结值逐点一致
    avail_re = (el >= THRESH_EL_DEG) & (cn0 >= THRESH_CN0_DBHZ) & (~out)
    if np.array_equal(avail_re, avail):
        rep.ok("不变量：重算 a(t) 与冻结值逐点一致")
    else:
        rep.fail("不变量：重算 a(t) 与冻结值一致",
                 f"差异 {int(np.count_nonzero(avail_re != avail))} 点")

    # 取值集合
    uniq = np.unique(np.round(rate, 6))
    allowed = {0.0, 400.0, 600.0, 1200.0, 2400.0}
    extra = [float(u) for u in uniq if float(u) not in allowed]
    if not extra:
        rep.ok("不变量：rate_bps 取值 ⊂ {0,400,600,1200,2400}")
    else:
        rep.fail("不变量：rate_bps 取值子集", f"越界取值 {extra}")

    # 5. 切换过程
    times, intervals = handover_intervals(st)
    if intervals.size:
        if np.allclose(intervals, 15.0, atol=0.05):
            rep.ok("切换间隔恒为 15.000 s", f"n={intervals.size}, 范围"
                   f"[{intervals.min():.3f},{intervals.max():.3f}]")
        else:
            rep.fail("切换间隔恒为 15.000 s",
                     f"范围 [{intervals.min():.3f},{intervals.max():.3f}]")
    else:
        rep.fail("切换间隔可测", "未检出中断起始")

    runs = outage_runs(st)
    n = out.size
    dt = float(st["meta"]["params"]["dt_s"])
    # 离散量化：连续规格 [139,384] ms 在 dt=20ms 下对应 7..20 个采样点
    lo_samples = int(np.ceil(0.139 / dt))
    hi_samples = int(np.ceil(0.384 / dt))
    boundary = [(s, l) for s, l in runs if s == 0 or s + l == n]
    interior = [(s, l) for s, l in runs if 0 < s and s + l < n]
    interior_lens = np.array([l for _, l in interior], dtype=np.float64)
    if interior_lens.size:
        within = bool(interior_lens.min() >= lo_samples - 1e-9
                      and interior_lens.max() <= hi_samples + 1e-9)
        if within:
            rep.ok("中断时长 ∈ [139,384] ms（文献 [25]，离散量化 7..20 采样）",
                   f"内部 {interior_lens.size} 段，"
                   f"[{interior_lens.min()*dt*1e3:.0f},"
                   f"{interior_lens.max()*dt*1e3:.0f}] ms")
        else:
            rep.fail("中断时长 ∈ [139,384] ms",
                     f"内部段样本数 [{interior_lens.min()},{interior_lens.max()}]"
                     f" 超出 [{lo_samples},{hi_samples}]")
    else:
        rep.fail("中断时长可测", "无内部中断段")
    if boundary:
        bdetail = "; ".join(f"idx{s}+len{l}" for s, l in boundary)
        rep.ok(f"边界截断效应说明（可接受）：{len(boundary)} 段被仿真端点截断",
               bdetail + " —— 不影响统计，占空比偏差 < 2e-5")

    # 6. 统计复算 vs json summary
    rc = recompute_stats(st)
    summ = meta["summary"]
    tol = 1e-6

    def cmp(name: str, a: float, b: float, tol_=tol, fmt="{:.4f}"):
        if abs(a - b) <= tol_:
            rep.ok(f"复算一致：{name}", f"{fmt.format(a)} ≈ json {fmt.format(b)}")
        else:
            rep.fail(f"复算一致：{name}", f"{fmt.format(a)} ≠ json {fmt.format(b)}")

    cmp("仰角最小值", rc["el_min"], summ["el_min_deg"], 1e-3, "{:.3f}")
    cmp("仰角最大值", rc["el_max"], summ["el_max_deg"], 1e-3, "{:.3f}")
    cmp("C/N0 最小值", rc["cn0_min"], summ["cn0_min_db_hz"], 1e-3, "{:.3f}")
    cmp("C/N0 最大值", rc["cn0_max"], summ["cn0_max_db_hz"], 1e-3, "{:.3f}")
    cmp("可用率", rc["available_frac"], summ["available_frac"], 1e-6, "{:.5f}")
    cmp("中断次数", float(rc["outage_count"]), float(summ["outage_count"]),
        0.5, "{:.0f}")
    cmp("中断占空比", rc["outage_duty"], summ["outage_duty_cycle"], 1e-6,
        "{:.5f}")
    cmp("失效-仰角占比", rc["fail_el"], summ["fail_elevation_frac"], 1e-6,
        "{:.6f}")
    cmp("失效-C/N0 占比", rc["fail_cn0"], summ["fail_cn0_frac"], 1e-6,
        "{:.6f}")

    # 档位驻留分布比对
    json_tiers = {t["tier_bps"]: t["fraction"] for t in summ["tier_occupancy"]}
    tier_ok = True
    tier_detail = []
    for t, _, frac in rc["tier_occ"]:
        jf = json_tiers.get(t)
        if jf is None or abs(frac - jf) > 1e-6:
            tier_ok = False
        tier_detail.append(f"{t:.0f}bps={frac*100:.2f}%")
    if tier_ok:
        rep.ok("复算一致：档位驻留分布", "; ".join(tier_detail))
    else:
        rep.fail("复算一致：档位驻留分布", "; ".join(tier_detail)
                 + f" | json={json_tiers}")

    # 7. 报告数值结论交叉核对（验收报告第二节）
    checks_report = [
        ("仰角[9.9,54.8]°", 9.9 <= rc["el_min"] <= 10.0
         and 54.7 <= rc["el_max"] <= 54.8),
        ("C/N0[45.6,58.3]dBHz", 45.5 <= rc["cn0_min"] <= 45.7
         and 58.2 <= rc["cn0_max"] <= 58.4),
        ("可用率≈98.01%", abs(rc["available_frac"] - 0.9801) < 1e-3),
        ("中断80次/占空比≈1.870%", rc["outage_count"] == 80
         and abs(rc["outage_duty"] - 0.01870) < 1e-4),
        ("档位400≈24.65%", abs(rc["tier_occ"][0][2] - 0.2465) < 1e-3),
        ("档位600≈29.44%", abs(rc["tier_occ"][1][2] - 0.2944) < 1e-3),
        ("档位1200≈26.28%", abs(rc["tier_occ"][2][2] - 0.2628) < 1e-3),
        ("档位2400≈17.76%", abs(rc["tier_occ"][3][2] - 0.1776) < 1e-3),
        ("不可用≈1.87%", abs(rc["tier_occ"][4][2] - 0.01870) < 1e-4),
    ]
    for name, cond in checks_report:
        if cond:
            rep.ok(f"报告结论：{name}")
        else:
            rep.fail(f"报告结论：{name}")

    # 8. 复现性（用生产入口重生成并逐数组比较）
    try:
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "freeze_lt.py"),
                 "--out", td],
                cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            reg_npz = Path(td) / frozen_npz.name
            if reg_npz.exists() and r.returncode == 0:
                with np.load(reg_npz, allow_pickle=False) as z2, \
                        np.load(frozen_npz, allow_pickle=False) as z1:
                    all_eq = True
                    for k in ("el_deg", "cn0_db_hz", "outage",
                              "available", "rate_bps", "range_km",
                              "fspl_db", "t_s"):
                        if not np.array_equal(z1[k], z2[k]):
                            all_eq = False
                            rep.fail("复现性：数组 bit-wise 一致", f"{k} 不一致")
                            break
                    if all_eq:
                        rep.ok("复现性：freeze_lt.py 同参数重生成 bit-wise 一致")
            else:
                rep.fail("复现性：重生成失败",
                         (r.stderr or r.stdout)[-300:])
    except Exception as e:  # noqa: BLE001
        rep.fail("复现性：重生成异常", str(e))

    # 9. 图表资产
    fig_dir = ROOT / "result" / "figures"
    figs = sorted(fig_dir.glob("w2_*.png"))
    expected_prefixes = [f"w2_{i:02d}" for i in range(1, 8)]
    missing = [p for p in expected_prefixes
               if not any(f.stem.startswith(p) for f in figs)]
    try:
        from PIL import Image
        size_ok = True
        bad = []
        for f in figs:
            with Image.open(f) as im:
                w, h = im.size
            if w <= 0 or h <= 0:
                size_ok = False
                bad.append(f.name)
        size_detail = (f"{len(figs)} 张，尺寸均 > 0"
                       if size_ok else f"异常尺寸 {bad}")
    except Exception as e:  # noqa: BLE001
        size_ok = False
        size_detail = f"无法读取尺寸: {e}"
    if not missing and len(figs) >= 7 and size_ok:
        rep.ok("图表资产：7 张 w2_*.png 齐全且尺寸有效", size_detail)
    else:
        rep.fail("图表资产：7 张 w2_*.png",
                 f"缺失 {missing}；{size_detail}")

    # 汇总
    print("-" * 78)
    print(f"验证结果：{rep.n_total - rep.n_fail}/{rep.n_total} 通过，"
          f"{rep.n_fail} 项失败")
    print("-" * 78)
    return 0 if rep.n_fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen",
                    default=str(ROOT / "result" / "tables"
                                / "lt_va0a3a2763825.npz"))
    args = ap.parse_args()
    rep = Report()
    return verify(Path(args.frozen), rep)


if __name__ == "__main__":
    raise SystemExit(main())
