"""W7 扩展：同口径分配机制对比 (a)(e)(f)。

与 ``w7_run.py`` 共用同一参数、冻结链路与流量，只跑新增的两臂，
用于论文 5.2 末的同口径对比小节。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.experiment.arms import (ARMS, EXTRA_ARMS, ArmSpec,     # noqa: E402
                                   run_arm)
from uavsc.experiment.fair import load_fair_config                # noqa: E402
from uavsc.loop import load_frozen_link                           # noqa: E402
from uavsc.shared.formulation import OptParams  # noqa: E402

TRAFFIC = ROOT / "params" / "traffic.yaml"
OUT = ROOT / "result" / "tables"
KEY_COLS = ("key", "deliverable_utility", "s_compliance_strict",
            "s_compliance_lenient", "s_coverage", "s_field_completeness",
            "feasible_frac", "c_cmd_success", "c_delivery_frac",
            "c_latency_p95_s", "t_delivery_frac", "mean_bits_sent",
            "mean_capacity_bits", "solve_ms_p99", "n_slots")


def load_all():
    p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    cfg = load_fair_config()
    return p, link, cfg


def run_one(spec: ArmSpec, p, link, cfg, dur: float) -> dict:
    t0 = time.time()
    res = run_arm(spec, p, link, TRAFFIC, cfg, duration_s=dur)
    d = res.to_dict()
    d["_wall_s"] = round(time.time() - t0, 1)
    return d


def brief(d: dict) -> str:
    return (f"U={d['deliverable_utility']:.4f} "
            f"达标={d['s_compliance_strict']:.3f} "
            f"宽松={d['s_compliance_lenient']:.3f} "
            f"可行={d['feasible_frac']:.3f} "
            f"指令={d['c_cmd_success']:.3f} "
            f"完整={d['s_field_completeness']:.3f} "
            f"P99={d['solve_ms_p99']:.1f}ms "
            f"({d['_wall_s']}s)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="check",
                    choices=["check", "lam", "full"])
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--lam", type=float, default=None,
                    help="full 模式下直接指定 λ，跳过扫描")
    args = ap.parse_args()

    p, link, cfg = load_all()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[env] duration={args.duration}s compute={cfg.compute_tops}TOPS "
          f"slot={cfg.slot_s}s")

    if args.mode == "check":
        d = run_one(ARMS["a"], p, link, cfg, args.duration)
        print("(a) 复现核对:", brief(d))
        return 0

    grid = [5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]
    rows: list[dict] = []
    if args.mode == "lam":
        print(f"[lam] 扫描 {len(grid)} 个 λ（等量预算）…")
        for lam in grid:
            spec = ArmSpec("e", f"(e) λ={lam:g}", "S2", "penalty", 1.0, None,
                           "λ 扫描", lam=lam)
            d = run_one(spec, p, link, cfg, args.duration)
            d["lam"] = lam
            rows.append(d)
            print(f"  λ={lam:>7g}  {brief(d)}")
        best = sorted(rows, key=lambda x: (-x["s_compliance_strict"],
                                           -x["deliverable_utility"]))[0]
        print(f"[lam] 词典序最优 λ={best['lam']:g}")
        (OUT / "w7_extra_lam.json").write_text(
            json.dumps([{k: d[k] for k in KEY_COLS + ("lam",)}
                        for d in rows], ensure_ascii=False, indent=2),
            encoding="utf-8")
        return 0

    lam = args.lam
    if lam is None:
        prev = OUT / "w7_extra_lam.json"
        if prev.exists():
            js = json.loads(prev.read_text(encoding="utf-8"))
            lam = sorted(js, key=lambda x: (-x["s_compliance_strict"],
                                            -x["deliverable_utility"]))[0]["lam"]
        else:
            lam = 100.0
    # e/f 必须沿用 EXTRA_ARMS 的定义（含北斗开关），否则会退化成单通道口径，
    # 与主臂不可比。λ 只在 e 上覆写。
    from dataclasses import replace as _replace
    specs = [ARMS["a"],
             _replace(EXTRA_ARMS["e"], lam=float(lam), note=f"λ={lam:g}"),
             EXTRA_ARMS["f"]]
    out = []
    for spec in specs:
        d = run_one(spec, p, link, cfg, args.duration)
        out.append(d)
        print(f"  {spec.key:2s} {brief(d)}")
    (OUT / f"w7_extra_{int(args.duration)}s.json").write_text(
        json.dumps([{k: d.get(k) for k in KEY_COLS} for d in out],
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
