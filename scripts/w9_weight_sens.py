"""5.6 权重稳健性：业务权重 ±50% 扰动对结论的影响。

基准权重 w_c : w_s : w_t = 0.40 : 0.40 : 0.20（见 3.4）。扰动取单类权重
±50%（其余保持），检验"硬约束可行率不随权重崩塌、任务价值随权重单调变化"。

用法：``python scripts/w9_weight_sens.py --duration 600``
输出：``result/tables/w9_weight_sens.json`` / ``.csv``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.experiment.arms import ARMS, run_arm          # noqa: E402
from uavsc.experiment.fair import load_fair_config        # noqa: E402
from uavsc.loop import load_frozen_link                   # noqa: E402
from uavsc.shared.formulation import OptParams            # noqa: E402

BASE = {"c": 0.40, "s": 0.40, "t": 0.20}

PROFILES: dict[str, dict[str, float]] = {
    "W0 基准 0.40/0.40/0.20": dict(BASE),
    "W1 指令 +50% 0.60/0.40/0.20": {**BASE, "c": 0.60},
    "W2 指令 −50% 0.20/0.40/0.20": {**BASE, "c": 0.20},
    "W3 监管 +50% 0.40/0.60/0.20": {**BASE, "s": 0.60},
    "W4 监管 −50% 0.40/0.20/0.20": {**BASE, "s": 0.20},
    "W5 状态 +50% 0.40/0.40/0.30": {**BASE, "t": 0.30},
    "W6 状态 −50% 0.40/0.40/0.10": {**BASE, "t": 0.10},
}


def with_weights(p: OptParams, w: dict[str, float]) -> OptParams:
    total = sum(w.values())
    for k, v in w.items():
        p.classes[k].w = v / total
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=600.0)
    args = ap.parse_args()

    link = load_frozen_link()
    cfg = load_fair_config()
    rows = []
    for name, w in PROFILES.items():
        p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
        with_weights(p, w)
        r = run_arm(ARMS["a"], p, link, ROOT / "params" / "traffic.yaml",
                    cfg, duration_s=args.duration)
        n = r.n_slots if hasattr(r, "n_slots") else int(args.duration)
        rows.append({
            "profile": name,
            "w": {k: round(v / sum(w.values()), 4) for k, v in w.items()},
            "utility": round(float(r.deliverable_utility), 4),
            "compliance": round(float(r.s_compliance_strict), 4),
            "feasible_frac": round(float(r.feasible_frac), 4),
            "infeasible_slots": int(round((1 - r.feasible_frac) * n)),
            "field_completeness": round(float(r.s_field_completeness), 4),
        })
        print(f"{name:28s} U={rows[-1]['utility']:.4f} "
              f"comp={rows[-1]['compliance']:.4f} "
              f"feas={rows[-1]['feasible_frac']:.4f}")

    out = ROOT / "result" / "tables" / "w9_weight_sens.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
