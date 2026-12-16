"""W9 北斗可用性对照：C7 跨时隙配额下双通道的边际贡献。

与 W7 共用同一内核与冻结链路，唯一差别是 ``ArmSpec.beidou``：

* ``a``  —— 完整方案（卫星 + 北斗补报，C7 为 60 s 窗口 1 帧）；
* ``g1`` —— 卫星单通道（关北斗，n_B≡0）。

方向为"减法对照"：主臂已含北斗，故由 ``a`` 减 ``g1`` 得到北斗的边际贡献。

输出 ``w9_beidou_{dur}s.json`` 与 ``w9_beidou.csv``，供论文 5.2 的
"双通道边际贡献"小节直接取数。

用法：``.venv/Scripts/python.exe scripts/w9_beidou.py --duration 600 1200``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.experiment.arms import ARMS, BEIDOU_ARMS, run_arm   # noqa: E402
from uavsc.experiment.fair import load_fair_config              # noqa: E402
from uavsc.loop import load_frozen_link                         # noqa: E402
from uavsc.shared.formulation import OptParams                  # noqa: E402

TRAFFIC = ROOT / "params" / "traffic.yaml"
OUT = ROOT / "result" / "tables"
COLS = ("key", "duration_s", "deliverable_utility", "s_compliance_strict",
        "s_compliance_lenient", "feasible_frac", "infeasible_slots",
        "beidou_frames", "beidou_bits", "solve_ms_mean", "solve_ms_p99",
        "mean_bits_sent", "mean_capacity_bits", "beidou_enabled")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, nargs="+", default=[600.0, 1200.0])
    args = ap.parse_args()

    p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    cfg = load_fair_config()
    arms = [("a", ARMS["a"]), ("g1", BEIDOU_ARMS["g1"])]

    rows: list[dict] = []
    for dur in args.duration:
        for key, spec in arms:
            t0 = time.time()
            r = run_arm(spec, p, link, TRAFFIC, cfg, duration_s=dur)
            d = r.to_dict()
            d["duration_s"] = dur
            d["infeasible_slots"] = int(round(
                (1.0 - r.feasible_frac) * r.n_slots))
            d["wall_s"] = round(time.time() - t0, 1)
            d["beidou_enabled"] = bool(spec.beidou)
            rows.append(d)
            print(f"{int(dur)}s {key:>2}: U={r.deliverable_utility:.4f} "
                  f"达标={r.s_compliance_strict:.4f} "
                  f"可行={r.feasible_frac:.4f} "
                  f"北斗={r.beidou_frames}帧/{r.beidou_bits:.0f}bit "
                  f"P99={r.solve_ms_p99:.2f}ms ({d['wall_s']}s)")

    OUT.mkdir(parents=True, exist_ok=True)
    js = OUT / "w9_beidou.json"
    js.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    csv_path = OUT / "w9_beidou.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(COLS))
        w.writeheader()
        for d in rows:
            w.writerow({k: d.get(k) for k in COLS})
    print(f"[saved] {js}\n[saved] {csv_path}")

    # 边际贡献摘要
    for dur in args.duration:
        off = next(d for d in rows if d["key"] == "g1"
                   and d["duration_s"] == dur)
        on = next(d for d in rows if d["key"] == "a"
                  and d["duration_s"] == dur)
        print(f"[Δ {int(dur)}s 北斗] 效用 "
              f"{on['deliverable_utility'] - off['deliverable_utility']:+.4f} "
              f"达标 {on['s_compliance_strict'] - off['s_compliance_strict']:+.4f} "
              f"不可行 {off['infeasible_slots']} → {on['infeasible_slots']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
