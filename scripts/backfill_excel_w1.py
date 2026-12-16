"""把 W1 指令深挖与 c 类口径统一的修正回填到排期 Excel。

修正内容（2026-10-10）：
1. 指令事件数去重口径：183 次 → 12 次
2. c 类三层细分：任务级 / 平台级 / 控制级
3. 数据缺口与补齐：公开日志 6 份补上任务级指令、有效经纬度、悬停样本
4. c 类码率口径统一到全量 10 份日志（第三轮）：三层分解进主表、
   两处小样本结论被推翻、突发峰值成为唯一真实约束

幂等：检测到既有区块先清除再重写，重复执行不会叠行。
健壮：原文件被 Excel 占用时回退到带后缀的新文件。
"""
from __future__ import annotations

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from pathlib import Path

XL = Path("C:/Users/Administrator/WorkBuddy/博士论文/面向低空监管_两月仿真验证排期.xlsx")
#: 输出目标。默认覆盖原文件；若原文件被 Excel 占用则回退到带后缀的新文件。
XL_FALLBACK = Path("C:/Users/Administrator/WorkBuddy/博士论文/"
                   "面向低空监管_两月仿真验证排期_W1修正_20261010.xlsx")

HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
HEAD_FONT = Font(bold=True, color="FFFFFF", size=11)
WARN_FILL = PatternFill("solid", fgColor="FFF2CC")
FIX_FILL = PatternFill("solid", fgColor="E2EFDA")
NEW_FILL = PatternFill("solid", fgColor="DEEBF7")
WRAP = Alignment(wrap_text=True, vertical="top")

ROWS = [
    ("", "", "", ""),
    ("【W1 指令深挖、c 类口径统一（2026-10-10 第二/三轮）】", "", "", ""),
    ("7. 【口径修正】指令事件数虚增 15 倍：vehicle_command 原始记录 183 条，"
     "去重后仅 12 次事件。根因是遥控链路在无状态信道上按帧重发同一条指令"
     "（clover12 中 DO_SET_MODE 在 3 秒内连发 30 次、ARM_DISARM 在 0.8 秒内连发 9 次，"
     "参数完全一致、间隔 ~100ms）。去重实现见 dedup_commands()，"
     "窗口 COMMAND_DEDUP_WINDOW_S=2.0s。此修正使「指令外传不需高频通道」的论断强了一个数量级。",
     "影响", "c 类建模、W5 分配算法", "研究内容一、三"),
    ("8. 【c 类三层细分】原口径把 c 类统称「任务级指令」，实测发现自采日志中"
     "任务级指令为 0 条，全部是平台操作指令。现细分："
     "① 任务级（改变飞什么）= MISSION_ITEM / NAV_WAYPOINT/LOITER_*/TAKEOFF/LAND/RTL / "
     "DO_REPOSITION / DO_SET_ROI —— 语义提炼的唯一对象；"
     "② 平台级（改变怎么飞）= DO_SET_MODE / COMPONENT_ARM_DISARM / DO_SET_PARAMETER —— 1–2 bit 可承载；"
     "③ 控制级 = SET_ATTITUDE_TARGET / SET_POSITION_TARGET_* / vehicle_rates_setpoint —— 不上链（闭环内环）。"
     "判据见 COMMAND_LEVEL_MAP。",
     "定义", "c 类正式定义", "研究内容一"),
    ("9. 【数据缺口已补】原 4 份自采日志缺任务级指令、缺有效 GPS、且 clover 三段为"
     "同一任务重复录制。已从 PX4 Flight Review 补入 6 份公开日志"
     "（四旋翼/固定翼/VTOL/六旋翼/八旋翼/倾转，总航时约 640 min）："
     "① position_setpoint_triplet 最多 38640 条，覆盖 POSITION/LOITER/TAKEOFF/LAND/IDLE；"
     "② current.lat/lon 非零占比 >99.9%；"
     "③ 倾转 VTOL 日志含 3 段真实悬停：486.9s / 58.3s / 772.7s。",
     "数据", "W2/W4 实测输入", "支撑性工作"),
    ("10. 【悬停样本】mission_deepdive.py 从倾转 VTOL 日志提取 type=LOITER 且驻留"
     "≥5s 的段共 3 个，最长 772.7s（12.9min）——即「飞到某点后悬停数分钟」的真实样本，"
     "可用于标定任务级语义的时间尺度与事件触发阈值。",
     "标定", "事件触发阈值", "研究内容一"),
    ("11. 【GPT/岗位影响】本组自采 4 份日志去重后指令事件仅 12 次"
     "（DO_SET_MODE 5 + ARM_DISARM 6 + SENSOR_PRESSURE_CAL 1），"
     "且实际只有 2 种平台级命令类型；任务级命令类型为 0 种。"
     "该稀疏度可直接用于论证「指令通道只需极低占空比」。",
     "结论", "论证指令通道低占空比", "研究内容一、三"),
    ("12. 【新增测试】tests/test_command_semantics.py 16 项守口径测试全部通过："
     "去重折叠/参数区分/时间窗/ragged params/单位约定/真实数据去重生效/"
     "层级覆盖完整性/NAV_*属任务级/模式解锁属平台级/"
     "自采日志无任务级指令（结论哨兵）/公开日志含任务证据/含 LOITER 类型/"
     "vehicle_command 占 c 类<5%/控制内环占 c 类>80%/事件率降 10 倍以上/各口径不超上限。"
     "测试总数 59 → 75，全部通过。",
     "验证", "守住新口径不漂移", "支撑性工作"),
    ("13. 【c 类码率构成】原汇报的「c 类 2841 bps」是**全部 c 类 topic 之和**（自采 4 份日志），"
     "其构成为：vehicle_rates_setpoint 1265.6 bps（44.5%）+ vehicle_attitude_setpoint 1053.6 bps（37.1%）"
     "+ trajectory_setpoint 298.6 bps（10.5%）+ manual_control_setpoint 112.9 bps（4.0%）"
     "+ offboard_control_mode 42.2 bps（1.5%）+ vehicle_control_mode 28.3 bps（1.0%）"
     "+ vehicle_command 17.0 bps（0.6%）+ position_setpoint_triplet 11.0 bps（0.4%）+ 其余 11.9 bps。"
     "**前两项为控制内环，从不上链**。真正需外传的指令通道占带宽可忽略。",
     "重算", "c 类码率构成", "研究内容一、三"),
    ("14. 【c 类码率口径统一（第三轮，权威口径）】已把统计范围从自采 4 份（66 min）"
     "扩到全量 10 份（自采+公开，705 min），并让 class_bps.csv 拆出三层、"
     "semantic_budget.csv 新增控制内环单列。全量口径："
     "c 类可上链 5949 bps（c::task 5355.6 + c::platform 593.4），"
     "控制内环 c::control 11065.1 bps（单列剔除）；"
     "上链合计 63933.1 bps。此前「c 类自身即超 2400 bps」的命题不成立。",
     "重算", "全工作区口径统一", "研究内容一、三"),
    ("15. 【c 类四口径重算（全量日志）】按去重后真实事件"
     "（scripts/c_class_rate.py，产出 result/tables/c_class_rate.csv）："
     "A 原始记录全量搬运 = 2.99 bps（占 2400 bps 上限 0.12%）；"
     "B' 去重后 MAVLink 帧 47B = 1.47 bps（0.06%）；"
     "B 去重后事件码 152 bit = 0.59 bps（0.02%）；"
     "C 去重+枚举编码 8 bit = 0.03 bps（0.00%）。"
     "原始记录 336 条 → 去重事件 165 次（虚增 2.0×）。"
     "**无论哪个口径 c 类都远低于 2400 bps。**",
     "结论", "c 类不构成带宽瓶颈", "研究内容一、三"),
    ("16. 【两处结论被全量数据推翻（重要）】① 去重倍数从自采的 15.2× 降到 2.0×——"
     "自采样本几乎全是重复 DO_SET_MODE，去重效果被高估；公开日志含大量语义各不相同的"
     "真实航点指令（param5/6 是经纬度连续量），去重空间自然小。"
     "② 枚举压缩 47× 不成立，仅为乐观下界——全量日志 param1 有 40 种取值、param5/6 是连续坐标，"
     "信息量下界从 5.8 bit/事件升到 35.4 bit/事件。真实编码应参考口径 B（152 bit 事件码）。"
     "**教训：小样本结论不可外推，须以全量日志为准。**",
     "修正", "W5 编码方案选型", "研究内容三"),
    ("17. 【突发峰值（唯一真实约束）】事件簇内瞬时速率达 95.0 Hz ≈ 35.7 kbps"
     "（全量日志口径，自采为 69.0 Hz ≈ 25.9 kbps），比均值高 4 个数量级。"
     "信道必须能短时承载突发——这是 W5 分配算法的关键约束，"
     "须在 Lyapunov/DRL 设计中显式建模突发到达过程。",
     "约束", "W5 须处理突发峰值", "研究内容三"),
    ("18. 【测试与纪律】守口径测试 75 → 84 项全部通过。新增覆盖："
     "c 类三层分解行存在性、可上链与内环的加和一致性、上链合计不含内环、"
     "semantic_budget 内环单列、classification_revision 持久为 list"
     "（修复 --semantic-set 重跑会冲掉历史修正记录的 bug）。"
     "旧合成表 class_summary.csv 已迁至 result/tables/_legacy/ 并标注作废。",
     "验证", "守住口径不漂移", "支撑性工作"),
]


def main() -> int:
    wb = openpyxl.load_workbook(XL)
    ws = wb["研究内容对应关系"]
    # 幂等：若已包含本轮标记，则先删除旧的本轮区块再重写
    marker = "【W1 指令深挖、c 类口径统一（2026-10-10 第二/三轮）】"
    hit = None
    for r in range(1, ws.max_row + 1):
        v = ws.cell(r, 1).value
        if v and v.startswith("【W1 指令深挖"):
            hit = r
            break
    if hit is not None:
        # 删除从 marker 起的所有行（含前面的空行）
        start_del = hit - 1 if ws.cell(hit - 1, 1).value in (None, "") else hit
        ws.delete_rows(start_del, ws.max_row - start_del + 1)
        print(f"[info] 检测到既有区块（行 {hit}），已清除后重写")

    start = ws.max_row + 1
    for i, (txt, tag, impact, rel) in enumerate(ROWS):
        r = start + i
        if i == 0:
            continue
        ws.cell(r, 1, txt).alignment = WRAP
        ws.cell(r, 2, tag).alignment = WRAP
        ws.cell(r, 3, impact).alignment = WRAP
        ws.cell(r, 4, rel).alignment = WRAP
        if txt.startswith("【"):
            for c in range(1, 5):
                ws.cell(r, c).fill = HEAD_FILL
                ws.cell(r, c).font = HEAD_FONT
        elif txt.startswith(("7.", "8.")):
            for c in range(1, 5):
                ws.cell(r, c).fill = WARN_FILL
        elif txt.startswith(("9.", "10.")):
            for c in range(1, 5):
                ws.cell(r, c).fill = NEW_FILL
        elif txt.startswith(("16.", "17.")):
            for c in range(1, 5):
                ws.cell(r, c).fill = WARN_FILL
        else:
            for c in range(1, 5):
                ws.cell(r, c).fill = FIX_FILL
    ws.column_dimensions["A"].width = 96
    ws.column_dimensions["B"].width = 8
    ws.column_dimensions["C"].width = 26
    ws.column_dimensions["D"].width = 20
    try:
        wb.save(XL)
        out = XL
    except PermissionError:
        wb.save(XL_FALLBACK)
        out = XL_FALLBACK
        print("[warn] 原文件被占用，已写入回退文件")
    print(f"[ok] 已追加 {len(ROWS)-1} 行到「研究内容对应关系」，"
          f"现在共 {ws.max_row} 行")
    print(f"[ok] 输出：{out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
