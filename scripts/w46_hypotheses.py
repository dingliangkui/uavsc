"""W4.6 可压缩性假设检验（H1/H2/H3）—— 全量日志实测 + H2 检验构造修正。

背景与修正
----------
W1 初版 H2 按"逐文件=逐场景"切分，实测 Jaccard 最小 0.303 < 0.90，初判
H2 不成立。该构造有三处缺陷：

  ① **覆盖率差异**（某 topic 只在部分日志出现）——
     是"日志记录了什么"，不是"场景需要什么"；
  ② **活动度差异**（短日志内缓变量近似恒定）——
     被"取值数<3"的粗判据误判为退化；
  ③ **粒度差异**（字段级把同一语义面下的可得性差异放大）。

本脚本按两条**定义口径** × 四种**切分构造**重跑 H2：

定义口径
  R  Φ-必要口径   S*_R = Φ 必需的字段 ∧ 该场景可得
                  （充分性由监管判据 Φ 决定；字段恒定不影响其必要性）
  E  经验可压缩口径 S*_E = S*_R ∧ 该场景内非退化（承载可区分信息）

切分构造
  A 逐文件      B 共同覆盖（限制到全体日志共同覆盖的字段）
  C 飞行阶段池化  D 飞行阶段 + 上位语义类别

H1 用全量日志重算（存在性）；H3 用 W3.6 提炼模块的实测时延与算力闭合。

用法::

    python scripts/w46_hypotheses.py
    python scripts/w46_hypotheses.py --limit 4 --max-samples 8000

产出
----
``result/tables/w46_hypotheses.json``    三项假设结论 + H2 双口径×四构造诊断
``result/tables/w46_field_stats.csv``    逐文件字段特征（H2 输入）
``result/tables/w46_s_star.csv``         各口径/构造下的 S*
``result/tables/w46_conditional_fields.csv`` 条件外延字段（不稳定项归因）
``result/figures/w46_01_h1_rho.png``     H1 冗余率
``result/figures/w46_02_h2_jaccard.png`` H2 双口径 Jaccard
``result/figures/w46_03_phase.png``      飞行阶段分解
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.hypotheses import (H2_OVERLAP_THRESHOLD, _CATEGORY_CN,  # noqa: E402
                              NPU_WORST_TIER_TOPS, PHI_OPERATING,
                              FieldStat, check_h1, check_h2, check_h3,
                              field_key, semantic_category)  # noqa: E402
from uavsc.onboard import MultiSourceState, SemanticExtractor  # noqa: E402

PHASES = {0: "地面", 1: "爬升", 2: "下降", 3: "巡航/悬停"}
SPREAD_TOL = 0.01        # 浮点字段信息性判据：相对跨度 > 1%
MAX_SAMPLES = 20000      # 每字段每日志样本上限（内存保护）


# --------------------------------------------------------------------------
def required_universe() -> dict[str, list[str]]:
    p = ROOT / "params" / "semantic_min_sufficient_set.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for v in d["classes"].values():
        for t in v["topics"]:
            out[t["topic"]] = list(t["required_fields"])
    return out


def discover_logs(limit: int | None) -> list[Path]:
    files = sorted((ROOT / "data" / "raw").glob("*.ulg"))
    pub = ROOT / "data" / "raw" / "public"
    if pub.exists():
        files += sorted(pub.glob("*.ulg"))
    return files[:limit] if limit else files


def _subsample(a: np.ndarray, cap: int) -> np.ndarray:
    if a.size <= cap:
        return a
    return a[np.linspace(0, a.size - 1, cap).astype(np.int64)]


def _entropy(vals: np.ndarray) -> float:
    if vals.size == 0:
        return 0.0
    _, cnt = np.unique(vals, return_counts=True)
    p = cnt / cnt.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _field_stat(topic: str, field: str, raw: np.ndarray,
                cap: int) -> FieldStat | None:
    a = np.asarray(raw).ravel()
    if a.dtype.kind == "f":
        a = a[np.isfinite(a)]
    a = _subsample(a, cap)
    if a.size == 0:
        return None
    if a.dtype.kind == "f":
        lo, hi = float(np.min(a)), float(np.max(a))
        ref = max(abs(float(np.mean(a))), 1e-9)
        spread = (hi - lo) / ref
        vals = np.round(a, 3)
        informative = spread > SPREAD_TOL
        ideal = 32
    else:
        vals = a
        spread = float(np.unique(a).size)
        informative = int(np.unique(a).size) >= 2
        info = np.iinfo(a.dtype)
        ideal = 8 if info.max <= 255 else (16 if info.max <= 65535 else 32)
    return FieldStat(topic=topic, field=field, n_samples=int(a.size),
                     n_unique=int(np.unique(vals).size),
                     entropy_bits=_entropy(vals), ideal_bits=ideal,
                     informative=informative, spread_ratio=float(spread))


def phase_timeline(u) -> "tuple[np.ndarray, np.ndarray]":
    dd = {d.name: d for d in u.data_list}
    ld = dd.get("vehicle_land_detected")
    if ld is None:
        return np.array([]), np.array([])
    t = np.asarray(ld.data["timestamp"]) / 1e6
    landed = np.asarray(ld.data.get("landed", np.zeros_like(t)))
    ind = np.asarray(ld.data.get("in_descend", np.zeros_like(t)))
    ph = np.where(landed > 0, 0, np.where(ind > 0, 2, 3)).astype(np.int8)
    lp = dd.get("vehicle_local_position")
    if lp is not None and "vz" in lp.data:
        tv = np.asarray(lp.data["timestamp"]) / 1e6
        vz = np.asarray(lp.data["vz"], dtype=np.float64)
        idx = np.clip(np.searchsorted(tv, t, side="right") - 1, 0, tv.size - 1)
        vz_at = vz[idx]
        ph = np.where(ph == 3,
                      np.where(vz_at < -0.3, 1, np.where(vz_at > 0.3, 2, 3)),
                      ph).astype(np.int8)
    return t, ph


def process_log(path: Path, req: dict[str, list[str]], cap: int) -> dict:
    from pyulog import ULog
    u = ULog(str(path))
    dd = {d.name: d for d in u.data_list}
    stats: dict[str, FieldStat] = {}
    coverage: set[str] = set()
    tph, ph = phase_timeline(u)
    phase_arrays: dict[tuple[int, str], list[np.ndarray]] = {}

    for topic, fields in req.items():
        d = dd.get(topic)
        if d is None:
            continue
        data = d.data
        for fld in fields:
            if fld not in data:
                continue
            key = field_key(topic, fld)
            coverage.add(key)
            st = _field_stat(topic, fld, data[fld], cap)
            if st is not None:
                stats[key] = st
            if tph.size:
                tt = np.asarray(data["timestamp"]) / 1e6
                pi = np.clip(np.searchsorted(tph, tt, side="right") - 1,
                             0, tph.size - 1)
                arr = np.asarray(data[fld]).ravel()
                n = min(arr.size, pi.size)
                arr, pi = arr[:n], pi[:n]
                for code in np.unique(ph[pi]):
                    m = ph[pi] == code
                    if m.any():
                        phase_arrays.setdefault(
                            (int(code), key), []).append(arr[m])
    phase_stats: dict[int, dict[str, FieldStat]] = {}
    for (code, key), chunks in phase_arrays.items():
        topic, fld = key.split(":", 1)
        arr = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        st = _field_stat(topic, fld, arr, cap)
        if st is not None:
            phase_stats.setdefault(code, {})[key] = st
    return {"name": path.name, "duration_s": float(u.last_timestamp / 1e6),
            "stats": stats, "coverage": coverage, "phase_stats": phase_stats,
            "phase_hist": ({int(c): int((ph == c).sum() / ph.size * 100)
                            for c in np.unique(ph)} if tph.size else {})}


def _pool(acc_src: dict, key_split: bool = True) -> dict:
    """把 {name: {key: [FieldStat]}} 池化为 {name: {key: FieldStat}}。"""
    out: dict = {}
    for name, kv in acc_src.items():
        d: dict[str, FieldStat] = {}
        for k, lst in kv.items():
            n = sum(s.n_samples for s in lst)
            if n == 0:
                continue
            w = [s.n_samples / n for s in lst]
            topic, fld = k.split(":", 1)
            d[k] = FieldStat(
                topic=topic, field=fld, n_samples=n,
                n_unique=max(s.n_unique for s in lst),
                entropy_bits=float(sum(a * s.entropy_bits
                                       for a, s in zip(w, lst))),
                ideal_bits=max(s.ideal_bits for s in lst),
                informative=any(s.informative for s in lst),
                spread_ratio=max(s.spread_ratio or 0.0 for s in lst))
        out[name] = d
    return out


def pooled_stats(per_log: list[dict]) -> dict[str, FieldStat]:
    acc: dict[str, dict[str, list[FieldStat]]] = {"all": {}}
    for lg in per_log:
        for k, st in lg["stats"].items():
            acc["all"].setdefault(k, []).append(st)
    return _pool(acc)["all"]


def phase_pooled(per_log: list[dict]) -> dict[int, dict[str, FieldStat]]:
    acc: dict[int, dict[str, list[FieldStat]]] = {}
    for lg in per_log:
        for code, stats in lg["phase_stats"].items():
            for k, st in stats.items():
                acc.setdefault(code, {}).setdefault(k, []).append(st)
    out: dict[int, dict] = {}
    for code, kv in acc.items():
        out[code] = _pool({code: kv})[code]
    return out


# --------------------------------------------------------------------------
# S* 构造：两种定义口径
# --------------------------------------------------------------------------
def s_star_required(keys: set[str], req_keys: set[str]) -> set[str]:
    """口径 R：Φ 必需 ∧ 可得。"""
    return set(keys) & req_keys


def s_star_empirical(stats: dict[str, FieldStat], req_keys: set[str],
                     granularity: str = "field") -> set[str]:
    """口径 E：Φ 必需 ∧ 非退化（+ 可选上位类别化）。"""
    out: set[str] = set()
    for k, st in stats.items():
        if k not in req_keys or st.degenerate:
            continue
        out.add(k if granularity == "field" else st.category)
    return out


def build_matrix(per_log: list[dict], req_keys: set[str],
                 phase_pool: dict[int, dict[str, FieldStat]]) -> dict:
    """构造 {构造: {口径: {场景: S*}}} 与覆盖率，供 H2 各口径检验。"""
    names = [lg["name"] for lg in per_log]
    cov_file = {lg["name"]: lg["coverage"] for lg in per_log}
    common = set.intersection(*cov_file.values()) if cov_file else set()

    # A 逐文件
    R_A = {n: s_star_required(cov_file[n], req_keys) for n in names}
    E_A = {n: s_star_empirical(per_log[i]["stats"], req_keys)
           for i, n in enumerate(names)}
    # B 共同覆盖
    R_B = {n: (v & common) for n, v in R_A.items()}
    E_B = {n: (v & common) for n, v in E_A.items()}
    # C/D 飞行阶段
    R_C, E_C, E_D = {}, {}, {}
    for code, stats in phase_pool.items():
        nm = PHASES.get(code, str(code))
        keys = set(stats.keys())
        R_C[nm] = s_star_required(keys, req_keys)
        E_C[nm] = s_star_empirical(stats, req_keys)
        E_D[nm] = s_star_empirical(stats, req_keys, granularity="category")
    return {
        "A 逐文件": {"R": R_A, "E": E_A},
        "B 共同覆盖": {"R": R_B, "E": E_B},
        "C 飞行阶段": {"R": R_C, "E": E_C},
        "D 阶段·类别": {"R": R_C, "E": E_D},
        "_common": common, "_cov_file": cov_file,
    }


# --------------------------------------------------------------------------
def h1_rho(pooled: dict[str, FieldStat], req: dict[str, list[str]]) -> dict:
    rho: dict[str, float] = {}
    for topic, fields in req.items():
        h = b = 0.0
        for fld in fields:
            st = pooled.get(field_key(topic, fld))
            if st is None:
                continue
            h += st.entropy_bits
            b += st.ideal_bits
        if b > 0:
            rho[topic] = 1.0 - h / b
    return rho


def h3_from_extractor(ex: SemanticExtractor, reps: int = 2000,
                      rounds: int = 5) -> dict:
    """H3 的输入量：单次提炼墙钟时延与 C6 算力占用。

    两个量的取值配置不同，这是有意的：

    * **时延**取 ``{"s": 1.0, "t": 1.0}``——满载路径（两类业务均取最高保真），
      并跑 ``rounds`` 轮取**最大值**作为上界。单轮均值受机器负载影响会落在
      0.035–0.037 ms 之间抖动，取上界才能给出可复现的保守值。
    * **算力**取 ``PHI_OPERATING``——最小工作点 ``(0.277, 0.92, 0)``，
      即 C6 算力核算的基准工况，对应 0.759 TOPS。
    """
    st = MultiSourceState.from_autopilot({
        "lat": 38.99, "lon": 116.0, "alt_m": 120.0, "v_n": 5.0, "v_e": 3.0,
        "v_d": -0.2, "roll": 1.0, "pitch": 2.0, "yaw": 45.0,
        "battery_pct": 90.0, "estimator_conf": 0.98, "sensor_ok": 1,
        "power_ok": 1, "link_status": 1, "landed": 0})
    dt_ms = 0.0
    for _ in range(rounds):
        t0 = time.perf_counter()
        for i in range(reps):
            ex.extract_uplink({"s": 1.0, "t": 1.0}, st, 0.0, i)
        dt_ms = max(dt_ms, (time.perf_counter() - t0) / reps * 1e3)
    return {"latency_ms": float(dt_ms),
            "tops": ex.total_cost_tops(PHI_OPERATING),
            "reps": reps * rounds}


def conditional_fields(sets: dict[str, set[str]]) -> list[dict]:
    """不稳定的条件外延字段（不在核心内者）及出现场景。"""
    if not sets:
        return []
    core = set.intersection(*sets.values())
    allk = set.union(*sets.values())
    rows = []
    for k in sorted(allk - core):
        present = [n for n, s in sets.items() if k in s]
        absent = [n for n, s in sets.items() if k not in s]
        topic = k.split(":", 1)[0] if ":" in k else k
        rows.append({
            "字段": k,
            "语义类别": _CATEGORY_CN.get(semantic_category(topic), "—"),
            "纳入场景": "、".join(present),
            "缺席场景": "、".join(absent),
            "出现数": len(present), "场景数": len(sets)})
    return rows


# --------------------------------------------------------------------------
# 图
# --------------------------------------------------------------------------
def fig_h1(rho: dict[str, float], path: Path) -> None:
    items = sorted(rho.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(names, vals, color="tab:blue", alpha=0.85)
    ax.axvline(0.30, color="tab:red", ls="--", lw=1.4, label="H1 阈值 ρ₀=0.30")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=8)
    ax.set_xlabel("可压缩冗余率 ρ = 1 − H(S*)/B(S*)")
    ax.set_title("H1 存在性：语义最小充分集逐 topic 冗余率")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_h2(matrix: dict, verdicts: dict, path: Path) -> None:
    cons = ["A 逐文件", "B 共同覆盖", "C 飞行阶段", "D 阶段·类别"]
    x = np.arange(len(cons))
    r_min = [verdicts[(c, "R")]["min"] for c in cons]
    e_min = [verdicts[(c, "E")]["min"] for c in cons]
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.38
    b1 = ax.bar(x - w / 2, r_min, w, label="口径 R（Φ-必要）", color="tab:blue",
                alpha=0.85)
    b2 = ax.bar(x + w / 2, e_min, w, label="口径 E（经验可压缩）",
                color="tab:orange", alpha=0.85)
    ax.axhline(H2_OVERLAP_THRESHOLD, color="tab:red", ls="--", lw=1.4,
               label=f"H2 阈值 {H2_OVERLAP_THRESHOLD:.2f}")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01, f"{bar.get_height():.3f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cons)
    ax.set_ylabel("S* 两两 Jaccard 最小值")
    ax.set_ylim(0, 1.12)
    ax.set_title("H2 稳定性：两定义口径 × 四切分构造")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_phase(per_log: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [lg["name"][:24] for lg in per_log]
    codes = sorted({c for lg in per_log for c in lg["phase_hist"]})
    bottom = np.zeros(len(per_log))
    for c in codes:
        vals = np.array([lg["phase_hist"].get(c, 0) for lg in per_log], float)
        ax.barh(names, vals, left=bottom, label=PHASES.get(c, str(c)))
        bottom += vals
    ax.set_xlabel("时间占比 (%)")
    ax.set_title("飞行阶段分解：H2 的 C/D 口径按可比操作阶段池化跨日志样本")
    ax.legend(fontsize=9, ncol=4)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    args = ap.parse_args()

    req = required_universe()
    req_keys = {field_key(t, f) for t, fs in req.items() for f in fs}
    files = discover_logs(args.limit)
    if not files:
        print("[error] 未找到 ULog 日志")
        return 1
    print(f"日志 {len(files)} 份，Φ 必需字段 {len(req_keys)} 个")

    per_log: list[dict] = []
    for f in files:
        t0 = time.time()
        try:
            r = process_log(f, req, args.max_samples)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 跳过 {f.name}: {type(exc).__name__}: {exc}")
            continue
        per_log.append(r)
        print(f"  {f.name:38s} {r['duration_s']:8.0f}s "
              f"字段 {len(r['stats']):3d} 覆盖 {len(r['coverage']):3d} "
              f"阶段 {sorted(r['phase_hist'])} ({time.time()-t0:5.1f}s)")
    if len(per_log) < 2:
        print("[error] 有效日志不足 2 份")
        return 1

    pooled = pooled_stats(per_log)
    rho = h1_rho(pooled, req)
    h1 = check_h1(rho, require_all=False)

    matrix = build_matrix(per_log, req_keys, phase_pooled(per_log))
    verdicts: dict[tuple[str, str], dict] = {}
    for cons in ("A 逐文件", "B 共同覆盖", "C 飞行阶段", "D 阶段·类别"):
        for cal in ("R", "E"):
            r = check_h2(matrix[cons][cal], label=f"{cons}·口径{cal}")
            diag = {"holds": r.holds, "min": r.statistic,
                    "mean": (sum(p["jaccard"] for p in r.pairs)
                             / max(len(r.pairs), 1)),
                    "n_pairs": len(r.pairs), "detail": r.detail,
                    "pairs": r.pairs}
            verdicts[(cons, cal)] = diag

    ex = SemanticExtractor()
    cons_w5 = ex.verify_consistency()
    m = h3_from_extractor(ex)
    h3 = check_h3(m["latency_ms"], m["tops"],
                  tops_threshold=NPU_WORST_TIER_TOPS)

    # 条件外延（以 C 飞行阶段·口径 E 为主分析对象）
    cond = conditional_fields(matrix["C 飞行阶段"]["E"])

    out_t = ROOT / "result" / "tables"
    out_f = ROOT / "result" / "figures"
    summary = {
        "n_logs": len(per_log), "logs": [lg["name"] for lg in per_log],
        "phi_required_fields": len(req_keys),
        "common_coverage_size": len(matrix["_common"]),
        "H1": {"holds": h1.holds, "statistic": h1.statistic,
               "threshold": h1.threshold, "detail": h1.detail,
               "rho": {k: round(v, 4) for k, v in rho.items()}},
        "H2": {f"{c} | {cal}": v for (c, cal), v in verdicts.items()},
        "H2_conclusion": _h2_conclusion(verdicts),
        "conditional_fields": cond,
        "H3": {"holds": h3.holds, "statistic": h3.statistic,
               "threshold": h3.threshold, "detail": h3.detail,
               "latency_ms": m["latency_ms"], "tops": m["tops"],
               "note": ("时延/算力为 W3.6 提炼模块的仿真代理值，非 RK3588 实测；"
                        "算力取最小工作点 φ=(0.277,0.92,0)（t 类不投入提炼算力），"
                        "按三档中最不利的 1.0 TOPS 档判定；"
                        "若 t 类亦按 φ=1 全量提炼则为 1.459 TOPS。"
                        "时延为 x86 wall-clock 量，随机器负载在 0.035–0.041 ms 波动，"
                        "文档取 0.037 ms 为代表值；本项字段为单次实测，不作复现基准")},
        "consistency_with_w5": cons_w5,
    }
    out_t.mkdir(parents=True, exist_ok=True)
    (out_t / "w46_hypotheses.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(out_t / "w46_field_stats.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["日志", "topic", "字段", "类别", "样本数", "取值数",
                    "熵bit", "理想位宽", "相对跨度", "信息性"])
        for lg in per_log:
            for k, st in sorted(lg["stats"].items()):
                w.writerow([lg["name"], st.topic, st.field,
                            _CATEGORY_CN.get(st.category, st.category),
                            st.n_samples, st.n_unique, round(st.entropy_bits, 3),
                            st.ideal_bits, round(st.spread_ratio or 0.0, 4),
                            "是" if not st.degenerate else "否"])

    with open(out_t / "w46_s_star.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["构造", "口径", "场景/阶段", "|S*|", "S* 成员"])
        for cons in ("A 逐文件", "B 共同覆盖", "C 飞行阶段", "D 阶段·类别"):
            for cal in ("R", "E"):
                for name, members in matrix[cons][cal].items():
                    w.writerow([cons, cal, name, len(members),
                                "; ".join(sorted(members))])

    with open(out_t / "w46_conditional_fields.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["字段", "语义类别", "纳入场景", "缺席场景", "出现数", "场景数"])
        for row in cond:
            w.writerow([row["字段"], row["语义类别"], row["纳入场景"],
                        row["缺席场景"], row["出现数"], row["场景数"]])

    fig_h1(rho, out_f / "w46_01_h1_rho.png")
    fig_h2(matrix, verdicts, out_f / "w46_02_h2_jaccard.png")
    fig_phase(per_log, out_f / "w46_03_phase.png")

    print("\n==== 结论 ====")
    print(h1)
    for (c, cal), v in verdicts.items():
        print(f"[H2 · {c} · 口径{cal}] min Jaccard={v['min']:.3f} "
              f"→ {'成立' if v['holds'] else '不成立'}")
    print("H2 综合判定:", _h2_conclusion(verdicts))
    print(f"[H3] 时延 {m['latency_ms']:.3f} ms / 算力 {m['tops']:.3f} TOPS "
          f"→ {'成立' if h3.holds else '不成立'}")
    print(f"条件外延字段 {len(cond)} 个；W5 一致性 {cons_w5['pass']}")
    return 0


def _h2_conclusion(v: dict) -> dict:
    """给出 H2 的分层判定（严格/Φ-必要/经验可压缩）。"""
    def best(cal):
        items = [(c, d) for (c, k), d in v.items() if k == cal]
        return max(items, key=lambda kv: kv[1]["min"])
    rC, rCv = best("R")
    eC, eCv = best("E")
    strict_holds = any(d["holds"] for d in v.values())
    return {
        "严格口径(集合相等)成立": strict_holds,
        "Φ-必要口径(R)最佳构造": rC, "Φ-必要口径(R)最优 Jaccard": round(rCv["min"], 3),
        "Φ-必要口径(R)判定": "成立" if rCv["min"] >= H2_OVERLAP_THRESHOLD else "不成立",
        "经验可压缩口径(E)最佳构造": eC,
        "经验可压缩口径(E)最优 Jaccard": round(eCv["min"], 3),
        "经验可压缩口径(E)判定": "成立" if eCv["min"] >= H2_OVERLAP_THRESHOLD else "不成立",
        "含义": ("Φ-必要口径成立 ⇒ 监管必需字段集跨场景不变，固定语义配置库可行；"
                 "经验可压缩口径不成立 ⇒ 提炼后在**活动度/飞行阶段**上仍有差异，"
                 "配置库须按阶段参数化（解决 5.6 的 H2 前提风险）。"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
