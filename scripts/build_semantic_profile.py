"""由 W4.6 结果构建"固定核心 + 飞行阶段外延"语义配置表（W5.6 落地）。

用法::

    python scripts/build_semantic_profile.py

产出
----
``params/semantic_profile_w46.json``  阶段化语义配置表
``result/tables/w46_semantic_profile.csv``  各阶段字段集（可读）
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.ground.semantic_profile import (PHASES,
                                           build_semantic_profiles)  # noqa: E402


def main() -> int:
    tab = build_semantic_profiles()
    cov = tab.coverage()
    print("稳定核心 |S*_core| =", cov["core_size"])
    print("阶段外延规模:", cov["extension_size"])
    print("各阶段字段集规模:", cov["per_phase_size"])

    out_p = ROOT / "params" / "semantic_profile_w46.json"
    tab.to_json(out_p)
    print("写出:", out_p)

    out_c = ROOT / "result" / "tables" / "w46_semantic_profile.csv"
    out_c.parent.mkdir(parents=True, exist_ok=True)
    with open(out_c, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["阶段", "字段数", "条件外延字段", "字段集"])
        for code in sorted(PHASES):
            name = PHASES[code]
            members = tab.fields_for(name)
            ext = tab.conditional.get(name, set())
            w.writerow([name, len(members), "; ".join(sorted(ext)),
                        "; ".join(sorted(members))])
    print("写出:", out_c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
