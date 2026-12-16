"""场景测量统计（W1.3 早期版本，**已作废**）。

.. deprecated:: 2026-10-10
   本脚本基于**合成 MAVLink 日志**（``scripts/make_synth_log.py`` 生成），
   用于在真实日志到手前打通管线。真实 PX4 ULog 到手后，权威数据源已
   切换为 :mod:`scripts.ulog_stats`（ULog 后端），本脚本的产出仅作
   历史留痕，**不得再作为报告数字引用**。

   具体冲突：本脚本的 ``class_summary.csv`` 给出 c 类 56.5 bps，
   与 ``ulog_stats.py`` 的实测口径（c 类可上链 5949 bps / 自采 365 bps）
   不一致，且是基于合成数据。故输出目录降级到 ``result/tables/_legacy/``，
   并**不再写** ``docs/场景测量报告.md``（该文件现由 ulog_stats 独占）。

用法（仅作历史复现）::

    python scripts/stats.py data/raw/synth.mavlink --stamps data/raw/synth.mavlink.stamps.csv

输出（全部落在 ``result/tables/_legacy/``）
------------------------------------------
``_legacy/field_profile.csv``   字段级画像
``_legacy/class_summary.csv``   三类业务汇总（**合成数据，勿引用**）
``_legacy/redundancy.csv``      字段冗余度
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.logparse import (  # noqa: E402
    CLASS_NAMES,
    LogStats,
    parse_log,
    payload_bits_estimate,
)  # noqa: E402

TAB = ROOT / "result" / "tables"
LEGACY = TAB / "_legacy"
DOCS = ROOT / "docs"


# ---- 字段级画像 -------------------------------------------------------
def field_profile(stats: LogStats) -> pd.DataFrame:
    """逐报文的字段频次与净荷占比。

    净荷位数优先取真实 payload 字节数；无 payload 时按字段类型估算。
    """
    rows = []
    for rec in stats.records:
        bits = rec.payload_bytes * 8 or payload_bits_estimate(rec)
        for fname, _fmap in rec.fields.items():
            rows.append({
                "msgname": rec.msgname,
                "biz_class": rec.biz_class,
                "biz_class_cn": CLASS_NAMES.get(rec.biz_class, rec.biz_class),
                "field": fname,
                "msg_bits": bits,
            })
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    g = df.groupby(["msgname", "biz_class", "biz_class_cn", "field", "msg_bits"],
                  as_index=False).size()
    g = g.rename(columns={"size": "occurrences"})

    # 字段净荷占比：暂以“该字段在报文中占 1/N 份额”近似（N 为字段数）
    nfields = df.groupby(["msgname", "field"], as_index=False).size()
    nfields["n_fields"] = nfields["size"]
    g = g.merge(nfields[["msgname", "field", "n_fields"]], on=["msgname", "field"],
                how="left")
    g["field_share"] = 1.0 / g["n_fields"]

    # 每条报文的实测频次
    freq = Counter((r.msgname, r.biz_class) for r in stats.records)
    g["msg_freq_hz"] = g.apply(
        lambda x: freq[(x.msgname, x.biz_class)] / stats.duration_s
        if stats.duration_s > 0 else 0.0, axis=1)
    g["msg_payload_bits"] = g["msg_bits"]
    return g.sort_values(["biz_class_cn", "msgname", "field"]).reset_index(drop=True)


# ---- 字段冗余度 -------------------------------------------------------
def field_redundancy(stats: LogStats, max_msgs: int = 12) -> pd.DataFrame:
    """字段冗余度：数值字段的归一化 Shannon 熵。

    熵越接近 1，该字段携带的信息越"随机"、越不可压缩；
    熵越低说明取值集中在少数模式上，存在差分编码或查表压缩空间。
    这是"语义最小充分集"可压缩性假设（W1.4）的定量依据。
    """
    by_msg: dict[str, list[dict]] = defaultdict(list)
    for rec in stats.records:
        if len(by_msg[rec.msgname]) < max_msgs:
            by_msg[rec.msgname].append(rec.fields)

    rows = []
    for msgname, fsamples in by_msg.items():
        if len(fsamples) < 3:
            continue
        biz = next((r.biz_class for r in stats.records if r.msgname == msgname), "")
        keys = set().union(*(f.keys() for f in fsamples))
        for k in sorted(keys):
            vals = [f[k] for f in fsamples if k in f]
            if len(vals) < 3:
                continue
            uniq = len(set(map(str, vals)))
            counts = Counter(map(str, vals))
            n = sum(counts.values())
            ent = -sum((c / n) * math.log2(c / n) for c in counts.values() if c)
            rows.append({
                "msgname": msgname,
                "biz_class": biz,
                "biz_class_cn": CLASS_NAMES.get(biz, biz),
                "field": k,
                "n_samples": n,
                "n_unique": uniq,
                "norm_entropy": round(ent / math.log2(uniq), 4) if uniq > 1 else 0.0,
                "compressible": uniq < n,   # 有重复取值 → 可编码压缩
            })
    return pd.DataFrame(rows).sort_values(
        ["biz_class_cn", "msgname", "field"]).reset_index(drop=True) if rows \
        else pd.DataFrame()


# ---- 三类业务汇总 -----------------------------------------------------
def class_summary(stats: LogStats) -> pd.DataFrame:
    """按业务类别汇总：频次、单次净荷、链路占用（实测口径，不含协议开销）。

    开销由 ``uavsc.overhead`` 叠加，此处只报净荷口径，二者分列以避免混淆。
    """
    rows = []
    for cls, cnt in stats.per_class_counts.items():
        recs = [r for r in stats.records if r.biz_class == cls]
        bits = [(r.payload_bytes * 8 or payload_bits_estimate(r)) for r in recs]
        mean_bits = sum(bits) / len(bits) if bits else 0.0
        hz = cnt / stats.duration_s if stats.duration_s > 0 else 0.0
        rows.append({
            "biz_class": cls,
            "biz_class_cn": CLASS_NAMES.get(cls, cls),
            "count": cnt,
            "freq_hz": round(hz, 4),
            "mean_payload_bits": round(mean_bits, 1),
            "payload_demand_bps": round(mean_bits * hz, 1),
            "guarantee": {"c": "硬保障", "s": "硬保障(法规)",
                          "t": "尽力而为"}.get(cls, "—"),
        })
    return pd.DataFrame(rows).sort_values("biz_class").reset_index(drop=True)


def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(无数据)_"
    return df.to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="日志文件或目录")
    ap.add_argument("--glob", default="*.mavlink", help="目录模式下的匹配式")
    ap.add_argument("--stamps", default=None, help="旁路时间轴（单文件时可用）")
    ap.add_argument("--csv", action="store_true", help="仅导出 CSV（默认同时写 md）")
    args = ap.parse_args()

    targets: list[Path] = []
    for p in args.logs:
        path = Path(p)
        if path.is_dir():
            targets += sorted(path.rglob(args.glob))
        else:
            targets.append(path)
    if not targets:
        print("[warn] 未找到任何日志文件")
        return

    TAB.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    all_stats = []
    for t in targets:
        stamps = args.stamps
        if stamps is None:
            cand = Path(str(t) + ".stamps.csv")
            if cand.exists():
                stamps = str(cand)
        st = parse_log(t, keep_records=True, stamps=stamps)
        all_stats.append(st)
        print(f"[parse] {t.name}: {st.total_messages} 条, 解析率 {st.parse_rate:.1%}, "
              f"时长 {st.duration_s:.2f}s, 码率 {st.bit_rate_bps:.0f} bps")

    merged_records = [r for st in all_stats for r in st.records]
    if not merged_records:
        print("[warn] 无逐条记录（keep_records 未开启或解析失败）")
        return
    total_dur = sum(st.duration_s for st in all_stats)
    combined = LogStats(
        path=",".join(str(t.name) for t in targets), fmt="mixed",
        total_messages=sum(st.total_messages for st in all_stats),
        parsed_messages=sum(st.parsed_messages for st in all_stats),
        parse_failures=0,
        per_class_counts=dict(sum((Counter(st.per_class_counts)
                                   for st in all_stats), Counter())),
        per_msgname_counts=dict(sum((Counter(st.per_msgname_counts)
                                     for st in all_stats), Counter())),
        msgname_fields={}, duration_s=total_dur,
        bytes_on_disk=sum(st.bytes_on_disk for st in all_stats),
        records=merged_records)

    fp = field_profile(combined)
    red = field_redundancy(combined)
    summ = class_summary(combined)

    fp.to_csv(TAB / "field_profile.csv", index=False, encoding="utf-8-sig")
    red.to_csv(TAB / "redundancy.csv", index=False, encoding="utf-8-sig")
    LEGACY.mkdir(parents=True, exist_ok=True)
    summ.to_csv(LEGACY / "class_summary.csv", index=False,
                encoding="utf-8-sig")
    print("[deprecated] class_summary.csv 已迁至 result/tables/_legacy/，"
          "合成数据不作引用；权威口径见 ulog_stats.py")

    print("\n=== 三类业务汇总（实测净荷口径）===")
    print(summ.to_string(index=False))
    if not red.empty:
        n_c = int(red["compressible"].sum())
        print(f"\n字段冗余度：{n_c}/{len(red)} 个字段存在重复取值，具备编码压缩空间")

    if args.csv:
        return

    # Markdown 报告——**不再写 docs/场景测量报告.md**（该文件由
    # ulog_stats.py 独占，本脚本的合成数据会覆盖真实结果）。
    lines = [
        "> **[已作废合成数据]** 本报告由 scripts/stats.py 基于合成 MAVLink",
        "> 日志生成，仅用于历史留痕。权威报告见 docs/场景测量报告.md。", "",
        "# 场景测量报告（W1.3 早期合成版）", "",
        f"- 数据来源：{', '.join(t.name for t in targets)}",
        f"- 报文总数：{combined.total_messages}，解析率 {combined.parse_rate:.2%}",
        f"- 总时长：{combined.duration_s:.2f} s",
        f"- 实测码率：{combined.bit_rate_bps:.0f} bps"
        f"（对照链路档位 400 bps–2.4 kbps）",
        "", "> 注：本表数值为仿真生成，不得作为定量结论。", "",
        "## 1. 三类业务汇总", "", md_table(summ), "",
        "## 2. 字段级画像（报文 × 字段）", "", md_table(fp), "",
        "## 3. 字段冗余度", "",
        md_table(red), "",
    ]
    LEGACY.mkdir(parents=True, exist_ok=True)
    (LEGACY / "场景测量报告_合成版.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"-> {LEGACY / '场景测量报告_合成版.md'}")
    print(f"-> {TAB / 'field_profile.csv'}")


if __name__ == "__main__":
    main()
