"""复现开题报告表 2（带宽账本）与表 3（速率档位—保障能力对照）。

用法::

    python scripts/gen_budget_tables.py                # 打印 Markdown
    python scripts/gen_budget_tables.py --csv          # 同时导出 CSV
    python scripts/gen_budget_tables.py --fec 2.0      # 扫不同 FEC 码率

输出写入 result/tables/，作为 W1.5 的交付物；报告中"量级估算"的表述
应据此替换为本表的可复现数值。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.overhead import (  # noqa: E402
    RATE_TIERS,
    OverheadModel,
    default_services,
)  # noqa: E402

PARAMS = ROOT / "params" / "overhead.yaml"
OUTDIR = ROOT / "result" / "tables"


def build_table2(model: OverheadModel, services) -> tuple[list[str], list[list]]:
    header = ["业务", "单次净荷(bit)", "频次(Hz)", "净荷占用(bps)",
              "计入开销后(bps)", "占 400 bps 档", "保障层级"]
    rows = []
    for key in ("c", "s", "t"):
        svc = services[key]
        payload_bps = svc.payload_bits * svc.effective_freq_hz
        wire_bps = model.wire_bits(svc.payload_bits) * svc.effective_freq_hz
        share = model.rate_share(svc, 400)
        rows.append([
            svc.name,
            str(svc.payload_bits),
            f"{svc.effective_freq_hz:g}",
            f"{payload_bps:.0f}",
            f"{wire_bps:.0f}",
            f"{share:.0%}",
            "硬保障" if svc.guarantee == "hard" else "尽力而为",
        ])
    total_wire = model.total_demand_bps(services)
    rows.append([
        "合计", "—", "—", "—", f"{total_wire:.0f}",
        f"{total_wire / 400:.0%}", "—",
    ])
    return header, rows


def build_table3(model: OverheadModel, services) -> tuple[list[str], list[list]]:
    header = ["速率档位(bps)", "监管报送占用(bps)", "占档位容量",
              "任务语义可用净荷预算(bps)", "保障判定与业务策略"]
    rows = []
    s = services["s"]
    reg_wire = model.wire_bits(s.payload_bits) * s.effective_freq_hz
    strategy = {
        2400: "三类业务可同时承载，任务语义可常态回传",
        1200: "指令与监管可保障，任务语义须降帧或降语义粒度",
        600: "仅指令与监管可保，任务语义退化为事件触发的极简语义",
        400: "报送须经端侧语义提炼压低净荷方可达标；任务载荷语义仅保留应急级",
    }
    for tier in RATE_TIERS:
        share = reg_wire / tier
        budget = model.payload_budget_bps(s, tier)
        rows.append([
            str(tier),
            f"{reg_wire:.0f}",
            f"{share:.0%}",
            "无余量" if budget <= 0 else f"{budget:.0f}",
            strategy[tier],
        ])
    return header, rows


def md_table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="同时导出 CSV")
    ap.add_argument("--fec", type=float, default=None,
                    help="覆盖 FEC 码率（默认取 YAML 值）")
    args = ap.parse_args()

    model = OverheadModel.from_yaml(PARAMS)
    if args.fec is not None:
        model = OverheadModel(model.header_bytes, model.crc_bytes,
                              args.fec, model.guard_bits_per_frame)
    services = default_services()
    model.validate(services)

    OUTDIR.mkdir(parents=True, exist_ok=True)

    print(f"参数口径：封装头 {model.header_bytes} B / CRC {model.crc_bytes} B / "
          f"FEC {model.fec_ratio}")
    print(f"k(P) = 1 + (H+C)*8/P × fec —— 固定头开销使 k 随净荷减小而升高\n")

    for name, (h, r) in (("表2 窄带链路带宽账本", build_table2(model, services)),
                         ("表3 速率档位—业务保障能力对照", build_table3(model, services))):
        print(f"### {name}\n")
        print(md_table(h, r))
        print()
        if args.csv:
            import csv
            safe = name.split()[0]
            with open(OUTDIR / f"{safe}.csv", "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(h)
                w.writerows(r)
            print(f"-> {OUTDIR / f'{safe}.csv'}")

    print("核心结论核验：")
    s = services["s"]
    print(f"  400 bps 档监管占用率 = {model.rate_share(s, 400):.0%}"
          f"（报告表 2 结论：占满甚至超出容量）")
    print(f"  三类业务合计需求 = {model.total_demand_bps(services):.0f} bps"
          f" vs 最低档 400 bps")


if __name__ == "__main__":
    main()
