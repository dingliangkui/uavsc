"""c 类（指令）语义码率重算——按**去重后的真实事件**而非原始记录数。

背景
----
原口径把 c 类码率按 ``vehicle_command`` 的**原始记录数**计入，得 2841 bps。
但 W1 深挖（2026-10-10）发现：记录数 ≠ 事件数。遥控链路在无状态信道上
按帧重发同一指令，实测虚增 11–23 倍。去重后 183 条记录仅 12 次事件。

因此 c 类码率必须分两种口径重算：

- **口径 A（保持量上报）**：按原始记录率 × 单帧字节数。这是"不做任何
  处理直接把 MAVLink 流搬上星"的码率——即 S0 基线。
- **口径 B（事件触发上报）**：按去重后事件率 × 单帧字节数。这是"识别出
  重传并只报一次"的码率——需要端侧做**去重 + 事件检测**。

两者的差额即"去重"这一动作本身的收益。

此外还有第三层，对应 C1 约束（指令语义错误率 P_e^c = 0 禁止语义提炼）：

- **口径 C（平台级枚举压缩）**：平台级指令（DO_SET_MODE / ARM_DISARM）
  参数取值是**极小的枚举集合**，可不做语义提炼、只做无损枚举编码。
  实测 p1 只有 {1, 129}、p2 只有 {4, 6}——信息量仅 1–2 bit，
  而非 MAVLink 的 264 bit 帧。

产出：``result/tables/c_class_rate.csv``
"""

from __future__ import annotations

import collections
import csv
import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
from pyulog import ULog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# feature_stats 是脚本，按路径加载
_spec = importlib.util.spec_from_file_location(
    "feature_stats", ROOT / "scripts" / "feature_stats.py")
fs = importlib.util.module_from_spec(_spec)
sys.modules["feature_stats"] = fs
_spec.loader.exec_module(fs)

#: MAVLink v2 ``COMMAND_LONG`` 帧的实际线上字节数
#: 8(magic+len+incompat+compat+seq+sysid+compid) + 1(msgid×3B 扩展) +
#: 33(payload) + 2(CRC) = 47 B
MAVLINK_COMMAND_LONG_BYTES = 47

#: 去重后单条指令若用**紧凑事件码**承载所需的位数。
#: 构成：command_id 16 bit + target 8 bit + param1..7 各 16 bit = 152 bit,
#: 但实测 param 高度稀疏（多为 0），按有效参数计。
EVENT_CODE_BITS = 152

#: 平台级指令的**枚举无损编码**位数。
#: 实测 p1 ∈ {1, 129}（2 值）、p2 ∈ {4, 6}（2 值），
#: 加 command_id 仅 2 种 → log2(2)+log2(2)+log2(2) = 3 bit，取 8 bit 含余量。
PLATFORM_ENUM_BITS = 8


def collect_commands(files: list[str]) -> dict:
    """收集全部指令，返回原始记录序列与去重后事件序列。"""
    raw = []          # [(span_s, n_raw, n_ev, counter_raw, counter_ev)]
    total_span = 0.0
    total_raw = 0
    total_ev = 0
    enum_params = collections.defaultdict(set)
    cmd_set = set()
    for f in files:
        u = ULog(f)
        span = (u.last_timestamp - u.start_timestamp) / 1e6
        total_span += span
        for d in u.data_list:
            if d.name != "vehicle_command":
                continue
            ts = d.data["timestamp"]
            cmd = d.data["command"]
            params = {k: np.asarray(d.data[k], dtype=np.float64)
                      for k in ("param1", "param2", "param3", "param4",
                                "param5", "param6", "param7")
                      if k in d.data}
            plist = list(params.values())
            idx = fs.dedup_commands(ts, cmd, plist)
            n_raw, n_ev = int(len(ts)), int(len(idx))
            total_raw += n_raw
            total_ev += n_ev
            cr = collections.Counter(int(c) for c in np.asarray(cmd))
            ce = collections.Counter(int(cmd[i]) for i in idx)
            raw.append((Path(f).name, span, n_raw, n_ev, cr, ce))
            for i in idx:
                cmd_set.add(int(cmd[i]))
                for k, arr in params.items():
                    enum_params[k].add(round(float(arr[i]), 6))
    return {"per_file": raw, "total_span": total_span,
            "total_raw": total_raw, "total_ev": total_ev,
            "enum_params": enum_params, "cmd_set": cmd_set}


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "data" / "raw" / "**" / "*.ulg"),
                           recursive=True)
                   or glob.glob(str(ROOT / "data" / "raw" / "*.ulg")))
    if not files:
        print("无样本")
        return 1
    r = collect_commands(files)
    span = r["total_span"]
    n_raw, n_ev = r["total_raw"], r["total_ev"]

    print("=" * 78)
    print("c 类语义码率重算（按去重后真实事件）")
    print("=" * 78)
    print(f"总时长 {span:.1f} s（{span/60:.1f} min），样本 {len(files)} 份")
    print()
    print(f"{'文件':34s} {'时长s':>8s} {'原始':>6s} {'去重':>6s} {'原始Hz':>9s} {'去重Hz':>9s}")
    for name, sp, nr, ne, _a, _b in r["per_file"]:
        print(f"{name:34s} {sp:8.1f} {nr:6d} {ne:6d} {nr/sp:9.5f} {ne/sp:9.5f}")

    print()
    hz_raw = n_raw / span
    hz_ev = n_ev / span
    print(f"原始记录率  {hz_raw:.5f} Hz（{n_raw} 条 / {span:.0f} s）")
    print(f"去重事件率  {hz_ev:.5f} Hz（{n_ev} 次 / {span:.0f} s）")
    print(f"虚增倍数    {hz_raw/hz_ev:.1f}×")
    print()

    # 口径 A：原始 MAVLink 帧全量搬运
    bps_A = hz_raw * MAVLINK_COMMAND_LONG_BYTES * 8
    # 口径 B：去重后事件，仍用完整事件码
    bps_B = hz_ev * MAVLINK_COMMAND_LONG_BYTES * 8
    bps_B2 = hz_ev * EVENT_CODE_BITS
    # 口径 C：去重 + 平台级枚举无损编码
    bps_C = hz_ev * PLATFORM_ENUM_BITS
    # 突发峰值：单次事件簇内最密并发（用于通道瞬时占用评估）
    peak_burst_hz = max((nr / min(sp, 1.0)) for _n, sp, nr, _e, _a, _b in r["per_file"] if nr)

    print("-" * 78)
    print(f"{'口径':52s} {'bps':>10s}")
    print("-" * 78)
    rows = [
        ("A. 原始记录全量搬运（MAVLink 帧 47B×8）", bps_A),
        ("B. 去重后事件，完整事件码（152 bit）", bps_B2),
        ("B'. 去重后事件，MAVLink 帧（对照）", bps_B),
        ("C. 去重 + 平台级枚举无损编码（8 bit）", bps_C),
    ]
    for label, v in rows:
        print(f"{label:52s} {v:10.2f}")
    print("-" * 78)
    print(f"去重收益（A→B'）      : {bps_A/max(bps_B,1e-9):.1f}× 压缩")
    print(f"编码收益（B'→C）      : {bps_B/max(bps_C,1e-9):.1f}× 压缩")
    print(f"合计（A→C）           : {bps_A/max(bps_C,1e-9):.1f}× 压缩")
    print()

    # 枚举发现
    import math
    print("平台级指令参数的枚举取值（检验无损枚举压缩假设）：")
    for k in sorted(r["enum_params"]):
        vals = sorted(r["enum_params"][k])
        nz = [v for v in vals if abs(v) > 1e-9]
        print(f"  {k}: {len(vals)} 种取值，非零 {len(nz)} 种"
              + (f"  {nz[:6]}" if nz else ""))
    k_bits = math.log2(max(len(r["cmd_set"]), 1))
    p_bits = sum(math.log2(max(len(r['enum_params'][k]), 1))
                 for k in r["enum_params"])
    print(f"  枚举信息量下界：command_id {k_bits:.1f} bit + "
          f"params {p_bits:.1f} bit = {k_bits+p_bits:.1f} bit/事件")
    if k_bits + p_bits <= 16:
        print("  → 枚举集合极小，无损枚举压缩成立。")
    else:
        print(f"  → 枚举集合不收敛（实际含航点/坐标等连续量），"
              f"枚举编码 8 bit 仅为**乐观下界**，")
        print(f"     真实需按 command_id + 有效参数编码，"
              f"参考口径 B（152 bit）更稳妥。")
    print()

    # 与 2400 bps 上限对比
    print(f"占 2400 bps 上限比例：")
    for label, v in rows:
        print(f"  {label:52s} {v/2400*100:7.2f}%")
    print()
    print(f"单次事件簇内峰值速率 ≈ {peak_burst_hz:.1f} Hz "
          f"→ {peak_burst_hz*MAVLINK_COMMAND_LONG_BYTES*8/1000:.1f} kbps"
          f"（瞬时，需信道能短时承载）")

    # 落盘
    out = ROOT / "result" / "tables" / "c_class_rate.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["口径", "说明", "码率bps", "占2400bps上限%"])
        notes = [
            ("A. 原始记录全量搬运", "MAVLink COMMAND_LONG 帧 47 B × 原始记录率", bps_A),
            ("B'. 去重后事件，MAVLink 帧",
             "MAVLink 帧 47 B × 去重事件率（对照组）", bps_B),
            ("B. 去重后事件，完整事件码",
             "紧凑事件码 152 bit × 去重事件率", bps_B2),
            ("C. 去重 + 平台级枚举无损编码",
             "平台级枚举无损编码 8 bit × 去重事件率（乐观下界）", bps_C),
        ]
        for label, note, v in notes:
            w.writerow([label, note, round(v, 2), round(v / 2400 * 100, 2)])
        w.writerow(["_原始记录率Hz", "去重前", round(hz_raw, 5), ""])
        w.writerow(["_去重事件率Hz", "去重后", round(hz_ev, 5), ""])
        w.writerow(["_虚增倍数", "原始/去重", round(hz_raw / hz_ev, 2), ""])
        w.writerow(["_去重收益×", "A→B'", round(bps_A / max(bps_B, 1e-9), 1), ""])
        w.writerow(["_编码收益×", "B'→C", round(bps_B / max(bps_C, 1e-9), 1), ""])
        w.writerow(["_合计压缩×", "A→C",
                    round(bps_A / max(bps_C, 1e-9), 1), ""])
        w.writerow(["_枚举信息量下界bit", "command_id+params（全量日志实测）",
                    round(k_bits + p_bits, 1), ""])
        w.writerow(["_簇内峰值Hz", "事件簇内瞬时并发",
                    round(peak_burst_hz, 1), ""])
        w.writerow(["_簇内峰值kbps", "峰值×47B×8",
                    round(peak_burst_hz * MAVLINK_COMMAND_LONG_BYTES * 8 / 1000, 1),
                    ""])
        w.writerow(["_样本文件数", "自采+公开", len(files), ""])
        w.writerow(["_总时长s", "", round(span, 1), ""])
    print()
    print(f"[ok] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
