"""把 W8 五项任务的进展回填到排期 Excel 的「周任务明细」表。"""

from __future__ import annotations

import sys
from pathlib import Path

import openpyxl

XLSX = (Path(__file__).resolve().parents[2]
        / "面向低空监管_两月仿真验证排期.xlsx")

NOTES: dict[str, tuple[str, str]] = {
    "8.1": ("已完成",
            "scripts/reproduce_all.py 一键复现：10 阶段（freeze/w2/w3/w36/"
            "w4/w46/w5/w6/w7/verify）465 s 全通过；68 项产物（冻结件+49 表+"
            "18 图）SHA-256 与冻结哈希逐点一致（差异 0）；--check-only 秒级"
            "核对"),
    "8.2": ("已完成",
            "数据集 v1.0（5 类 36 文件，各标来源脚本）+ 论文级图 13 张（实测"
            "字段/映射曲线族/三边权衡/性能边界/对照对比 5 类全覆盖，量纲已核）；"
            "补生成 w1_field_freq.png（原 W1 只有 CSV 无图）；清单 "
            "w8_dataset_manifest.json"),
    "8.3": ("已完成",
            "三处口径修订：①创新点二正文删'硬约束违例 0'（W7.8 已证伪），补 "
            "M3 判定(p=0.0078)与 R*=600/12000/120000 bps；②三层响应要点改双"
            "口径（严格 98.5%/宽松 99.9%）；③性能边界段补 W7 定量结论。"
            "'违例 0'残留归零；修改说明清单逐条标注来源"),
    "8.4": ("已完成",
            "论文一初稿《面向低空监管的无人机任务级指令与监管语义统一保真度"
            "度量方法》.docx（IMRaD 完整：引言/相关工作/方法/实验/结果/讨论/"
            "结论/8 参考文献）；核心=创新点一语义度量，数据全部可一键复现；"
            "走 tencent-docx 流水线 S1→S2→S3 产出"),
    "8.5": ("已完成",
            "缓冲未被机动消耗：M3 判定成立((a) 显著优于 (b)(c))，机动分支未"
            "触发；3 工日缓冲用于 8.1 回归确认/8.2 补图/8.3 口径修订。"
            "至此 W1–W8 共 51 项任务全部完成"),
}


def main() -> int:
    if not XLSX.exists():
        print(f"[skip] 未找到 {XLSX}")
        return 0
    wb = openpyxl.load_workbook(XLSX)
    ws = wb["周任务明细"]
    hit = 0
    for row in ws.iter_rows(min_row=2):
        key = str(row[0].value or "").strip()
        if key in NOTES:
            status, note = NOTES[key]
            row[11].value = status
            row[12].value = note
            hit += 1
    wb.save(XLSX)
    print(f"[ok] 回填 {hit} 行 → {XLSX}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
