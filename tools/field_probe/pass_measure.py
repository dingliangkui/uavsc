#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单星过境链路实测工具（现场采集 + 事件识别 + 报表打印）。

用途
----
把一台真实接收终端（卫星 modem / 信关板卡 / 通导算终端）在某次卫星过境
期间的观测序列采集下来，直接测出论文里需要的那几个量：

  * 连续可服务时长（单星过境时长）；
  * 星内波束切换次数、每次切换造成的中断毫秒数；
  * 随仰角变化是否发生调档、每一档的单段驻留时长；
  * 可行性速率下界（实测最低档位）及其出现时的 C/N0 与仰角。

本文件**不依赖本项目任何模块**，只依赖 Python 标准库（3.9+）。
串口采集需 `pyserial`，画图需 `matplotlib`，两者均为可选。

为什么不是仿真
--------------
仿真里"切换次数"由几何栅格算出来、"中断 139–384 ms"是抽样的先验区间，
这些只能作为设计假设。本工具测量的是真实设备的输出：C/N0、协商速率、
波束/卫星标识、时间戳。凡设备没上报的量，工具不会替你编，而是在报表
的「不可测量项」里写清楚缺什么、以及补齐它需要什么。

四个子命令
----------
    run       现场采集：一边采一边实时打印，Ctrl+C 结束即出完整报表
    analyze   离线复算：读已采好的 jsonl/csv（或在别处抓的日志）
    demo      生成一段合成样本，用于验证工具链本身（报表顶部标 [SIMULATED]）
    selftest  注入已知真值，断言分析器能原样测出来（不需要任何外部数据）

数据格式（最小可用）
--------------------
每行一个样本，JSON 或 CSV 均可，字段名可任选下列别名之一：

    t     time / ts / timestamp / utc / 时间      样本时刻（epoch 秒、ISO8601 或 HH:MM:SS.s）
    cn0   C/N0 / cn0_db_hz / snr / SNR / cinr     载噪比密度（dBHz）
    rate  rate_bps / bitrate / speed              当前协商速率（bps），0 表示链路断开
    beam  beam / beam_id / cell / cell_id         波束标识（用于判定星内切换）
    sat   sat / sat_id / satellite / svid         卫星标识（用于判定星间切换）
    el    el / elev / elevation / el_deg          仰角（度），有则用于标定台阶仰角

只有 `t` 与 `cn0`（或 `rate`）是必需的。缺 `beam` 就只能测中断、测不出
"切换了几次"——报表会明确降级，而不是用中断次数冒充切换次数。

一条命令跑通（无设备，先看工具长什么样）
----------------------------------------
    python pass_measure.py demo --out demo_pass.jsonl
    python pass_measure.py analyze demo_pass.jsonl --md demo_report.md

现场采集
--------
    # 设备自动吐行（最常见：AT 口或网口周期性上报）
    python pass_measure.py run --source stdin --hz 10 --out pass_20261116.jsonl

    # 串口轮询某条 AT 查询
    python pass_measure.py run --source serial --port COM3 --baud 115200 \
        --cmd "AT+CSQ" --cmd "AT+CGMR" --hz 5 \
        --cn0-regex 'CSQ: (\\d+)' --cn0-scale 0.2 --out pass.jsonl

    # HTTP JSON 接口
    python pass_measure.py run --source http --url http://10.0.0.2/status --hz 2 \
        --field cn0=cn0 --field rate=rate_bps --field beam=beam_id --field el=el_deg

    # 断线重连 TCP
    python pass_measure.py run --source tcp --addr 10.0.0.2:9000 --hz 10 --out pass.jsonl

判据（可调，默认取论文口径）
----------------------------
可服务：rate > 0（有速率上报时）且 C/N0 ≥ --cn0-floor（默认 45 dBHz，即最低档门限）。
中断：两类空洞都算，且必须分开统计——
      value 型：设备仍在输出，但速率归 0 或 C/N0 跌破门限；
      gap   型：设备在断链期间整个停止应答，靠「到达间隔异常」判定。
      只按字段判会把 gap 型空洞算成连续可服务，中断次数恒为 0。
      时长 ≥ --min-outage-ms（默认 50 ms）才计；更短的记为"零星丢样"。
切换：beam 标识发生变化。没有 beam 字段时**不猜**，只给下界与折算估计。
调档：rate 变化点，间隔 < --min-dwell-s 的往复抖动先合并再计数。

没有波束号、也没有事件日志怎么办
--------------------------------
这是最常见的现场条件，工具按以下顺序降级，并把降级写进报表：

  1. 切换次数 —— 不可测。只给「中断次数」作为下界，再按采样率折算漏检
     （--gap-range 给出预期的中断时长区间后，才给数量级可信的估计）；
  2. 中断时长 —— 可测但受采样周期限制。断流型空洞只能定位于 (n−1)P 与
     (n+1)P 之间，丢样不足 3 个时报表直接写"不可测"，不硬凑毫秒数；
  3. 档位 —— 设备不报速率时，用 --rate-from-cn0 由 C/N0 门限反推，报表
     标为"推导"，不冒充设备真实协商速率。

采样率决定一切，下表是 80% 检出率所需的最低频率（P 为采样周期）：

    中断时长   value 型（要 2 个样本）   gap 型（要 1 个样本）
    150 ms         12 Hz                    5 Hz
    250 ms          7 Hz                    3 Hz
    350 ms          5 Hz                    2 Hz

但"检出"不等于"测准"：要逐条报毫秒数，采样周期还得比中断时长小一个量级，
即 ≥20 Hz。达不到就只能报次数与占空比，报不了单次毫秒分布。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import socket
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

__version__ = "1.1.0"

# 终端在 Windows 默认 GBK，打印中文/特殊字符会炸；统一改 UTF-8。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass


# ==========================================================================
# 一、文本与表格工具（中英文混排对齐）
# ==========================================================================

_WIDE = (
    (0x1100, 0x115F), (0x2E80, 0x303E), (0x3041, 0x33FF), (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF), (0xA000, 0xA4CF), (0xAC00, 0xD7A3), (0xF900, 0xFAFF),
    (0xFE30, 0xFE6F), (0xFF00, 0xFF60), (0xFFE0, 0xFFE6), (0x20000, 0x3FFFD),
)


def dwidth(text: str) -> int:
    """按终端显示宽度计数（CJK 占 2 列）。"""
    width = 0
    for ch in text:
        code = ord(ch)
        if 0x0300 <= code <= 0x036F:      # 组合符，不占位
            continue
        if any(lo <= code <= hi for lo, hi in _WIDE):
            width += 2
        else:
            width += 1
    return width


def pad(text: str, width: int, align: str = "left") -> str:
    gap = max(width - dwidth(text), 0)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def table(headers: Sequence[str], rows: Sequence[Sequence[str]],
          aligns: Sequence[str] | None = None) -> str:
    """生成不带竖线的等宽表；空行用 '-' 占位。"""
    aligns = list(aligns or ["left"] * len(headers))
    cells = [[("-" if c is None or c == "" else str(c)) for c in r] for r in rows]
    widths = [dwidth(h) for h in headers]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], dwidth(c))
    sep = "  "
    lines = [sep.join(pad(h, widths[i], aligns[i]) for i, h in enumerate(headers))]
    lines.append(sep.join("-" * widths[i] for i in range(len(headers))))
    for r in cells:
        lines.append(sep.join(pad(c, widths[i], aligns[i]) for i, c in enumerate(r)))
    return "\n".join(lines)


def hr(char: str = "=", width: int = 78) -> str:
    return char * width


def fmt_s(x: float | None, nd: int = 1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def fmt_ms(x: float | None) -> str:
    return "-" if x is None else f"{x:.0f}"


def fmt_pct(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else f"{x * 100:.{nd}f}%"


def stats(values: Sequence[float]) -> dict[str, float] | None:
    """均值/中位/最值/标准差，空输入返回 None。"""
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return None
    vals.sort()
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    mid = n // 2
    median = vals[mid] if n % 2 else 0.5 * (vals[mid - 1] + vals[mid])
    return {"n": float(n), "mean": mean, "median": median,
            "min": vals[0], "max": vals[-1], "std": math.sqrt(var)}


def percentile(values: Sequence[float], q: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


# ==========================================================================
# 二、样本模型与解析
# ==========================================================================

#: 字段别名（全部转小写后比较）。现场设备命名五花八门，这里尽量宽。
ALIASES: dict[str, tuple[str, ...]] = {
    "t": ("t", "time", "ts", "timestamp", "utc", "datetime", "时间", "时刻"),
    "cn0": ("cn0", "c/n0", "cn0_db_hz", "cn0_dbhz", "cnr", "cinr", "snr", "snr_db"),
    "rate": ("rate", "rate_bps", "bitrate", "bitrate_bps", "speed", "throughput",
             "速率", "rate_kbps"),
    "beam": ("beam", "beam_id", "beamid", "cell", "cell_id", "cellid", "spot",
             "spot_id", "波束"),
    "sat": ("sat", "sat_id", "satid", "satellite", "satellite_id", "svid", "prn",
            "卫星"),
    "el": ("el", "elev", "elevation", "el_deg", "elevation_deg", "仰角"),
}


@dataclass
class Sample:
    """一个观测样本。缺失的量一律 None，绝不用 0 或插值填补。"""

    t: float                      # 相对首样本的秒
    cn0: float | None = None
    rate: float | None = None
    beam: str | None = None
    sat: str | None = None
    el: float | None = None
    raw_t: str | None = None      # 原始时间戳（用于报表回指）

    def servable(self, cn0_floor: float) -> bool | None:
        """是否处于可服务状态；两个量都缺则返回 None（无效样本）。"""
        if self.rate is not None:
            if self.rate <= 0:
                return False
        if self.cn0 is not None:
            if self.cn0 < cn0_floor:
                return False
        if self.rate is None and self.cn0 is None:
            return None
        return True


_ISO_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?"
    r"\s*(Z|[+-]\d{2}:?\d{2})?$")
_HMS_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?$")


def parse_time(value: Any) -> tuple[float, str]:
    """把各种时间写法解析成 epoch 秒。返回 (epoch, 原始串)。

    支持：数字（epoch 秒或毫秒自动判别）、ISO8601、``HH:MM:SS.s``、
    ``YYYY-MM-DD HH:MM:SS``。``HH:MM:SS`` 无日期时按当日处理（只用于相对差）。
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        return (v / 1000.0 if v > 1e11 else v), repr(value)

    text = str(value).strip()
    if not text:
        raise ValueError("空时间戳")
    try:
        v = float(text)
        return (v / 1000.0 if v > 1e11 else v), text
    except ValueError:
        pass

    m = _ISO_RE.match(text)
    if m:
        y, mo, d, hh, mi, ss, frac, tz = m.groups()
        micro = int((frac or "0").ljust(6, "0")[:6])
        if tz and tz != "Z":
            sign = 1 if tz[0] == "+" else -1
            body = tz[1:].replace(":", "")
            offset = sign * (int(body[:2]) * 3600 + int(body[2:4]) * 60)
        else:
            offset = 0
        dt = datetime(int(y), int(mo), int(d), int(hh), int(mi), int(ss), micro,
                      tzinfo=timezone.utc)
        return dt.timestamp() - offset, text

    m = _HMS_RE.match(text)
    if m:
        hh, mi, ss, frac = m.groups()
        sec = int(hh) * 3600 + int(mi) * 60 + int(ss)
        sec += float("0." + (frac or "0"))
        return float(sec), text

    raise ValueError(f"无法解析时间戳: {text!r}")


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in ("na", "n/a", "nan", "none", "null", "-", "--"):
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
    return float(m.group(0)) if m else None


def normalize_record(rec: dict[str, Any]) -> dict[str, Any]:
    """按别名把任意命名的字段映射到标准键。"""
    low = {str(k).strip().lower(): v for k, v in rec.items()}
    out: dict[str, Any] = {}
    for std, names in ALIASES.items():
        for name in names:
            if name in low:
                out[std] = low[name]
                break
        else:
            # 允许前缀匹配（如 cn0_est、beam_serving）
            for key, val in low.items():
                if any(key.startswith(n) or key.endswith(n) for n in names):
                    out[std] = val
                    break
    return out


def load_samples(path: Path) -> tuple[list[Sample], float]:
    """读 jsonl / json 数组 / csv。返回 (按时间排序的样本表, 绝对时间基准)。"""
    if not path.exists():
        raise SystemExit(f"找不到输入文件: {path}")
    suffix = path.suffix.lower()

    records: list[dict[str, Any]] = []
    if suffix == ".csv" or suffix == ".tsv":
        delim = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter=delim):
                records.append(dict(row))
    else:
        with path.open("r", encoding="utf-8-sig") as f:
            head = f.read(4096)
            f.seek(0)
            stripped = head.lstrip()
            if stripped.startswith("["):
                records = json.load(f)
            else:
                for lineno, line in enumerate(f, 1):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        print(f"[跳过] 第 {lineno} 行不是合法 JSON: {exc}", file=sys.stderr)

    if not records:
        raise SystemExit(f"{path} 里没有可用记录")

    raw: list[Sample] = []
    skipped = 0
    for rec in records:
        if not isinstance(rec, dict):
            skipped += 1
            continue
        norm = normalize_record(rec)
        if "t" not in norm:
            skipped += 1
            continue
        try:
            epoch, raw_t = parse_time(norm["t"])
        except ValueError:
            skipped += 1
            continue
        raw.append(Sample(
            t=epoch,
            cn0=_to_float(norm.get("cn0")),
            rate=_to_float(norm.get("rate")),
            beam=None if norm.get("beam") in (None, "") else str(norm["beam"]).strip(),
            sat=None if norm.get("sat") in (None, "") else str(norm["sat"]).strip(),
            el=_to_float(norm.get("el")),
            raw_t=raw_t,
        ))

    if not raw:
        raise SystemExit("所有记录都缺少数时间戳字段（t/time/ts/timestamp）")
    if skipped:
        print(f"[提示] 跳过 {skipped} 条无法解析的记录（缺时间戳或格式错误）",
              file=sys.stderr)

    raw.sort(key=lambda s: s.t)
    t0 = raw[0].t
    for s in raw:
        s.t -= t0
    return raw, t0


# ==========================================================================
# 三、事件识别（核心）
# ==========================================================================

@dataclass
class Interval:
    t0: float
    t1: float
    i0: int
    i1: int
    kind: str = "none"          # 归属：beam / sat / beamsat / none
    mech: str = "value"         # 检出机制：value（字段归零）/ gap（数据流断流）
    ms_hi: float | None = None  # 时长上界；仅 gap 型空洞与 net 不同（见 analyze）
    ms_lo: float | None = None  # 时长下界；gap 型为 span−2P，可能为 0（即不可测）

    @property
    def dur(self) -> float:
        return max(self.t1 - self.t0, 0.0)


@dataclass
class Event:
    t: float
    kind: str
    detail: str = ""


@dataclass
class ProbeConfig:
    """判定参数。默认值取论文口径，现场可按设备行为覆盖。"""

    cn0_floor: float = 45.0          # 最低档 C/N0 门限（dBHz）
    tiers_bps: tuple[float, ...] = (400.0, 600.0, 1200.0, 2400.0)
    tier_el_deg: tuple[float, ...] = (10.0, 15.0, 25.0, 40.0)
    tier_cn0_db: tuple[float, ...] = (45.0, 49.0, 52.0, 55.0)
    min_outage_ms: float = 50.0      # 短于此值的空洞记为零星丢样
    min_dwell_s: float = 1.0         # 档位抖动合并窗
    max_gap_s: float = 30.0          # 断链超过此值即判为另一次过境
    switch_radius_s: float = 1.5     # 中断与切换配对的时间容差（×中位采样间隔）
    el_min_deg: float | None = None  # 若设备上报仰角，可加仰角硬门限
    gap_factor: float = 3.0          # 已废弃，保留字段仅用于兼容旧配置
    gap_min_ms: float = 100.0        # 空洞的绝对下限（ms）
    gap_sigma_k: float = 4.0         # 超过「中位间隔 + k·σ」才算断流（σ 由 MAD 估计）
    rate_from_cn0: bool = False      # 无速率上报时，由 C/N0 门限反推档位
    assumed_gap_ms: tuple[float, float] | None = None   # 切换估计用的空洞时长假设


def load_events(path: Path, t0_abs: float) -> list[Interval]:
    """读设备事件日志（中断开始/结束），换算成与样本一致的相对时间。

    这是测量毫秒级中断最可靠的方式：轮询采样只能给出「采样间隔量级」的
    精度，而 modem/飞控的事件日志带微秒级时间戳。支持 csv / jsonl，列名
    任意（start/end、t0/t1、begin/finish、开始/结束）。

    ``t0_abs`` 是样本的绝对时间基准（load_samples 的第二个返回值），事件
    时间必须与之同基准（同一台机器、同一时钟）。
    """
    if not path.exists():
        raise SystemExit(f"找不到事件文件: {path}")
    recs: list[dict[str, Any]] = []
    if path.suffix.lower() in (".csv", ".tsv"):
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            recs = [dict(r) for r in csv.DictReader(f, delimiter=delim)]
    else:
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    starts = ("t0", "start", "begin", "t_start", "开始", "起始")
    ends = ("t1", "end", "finish", "t_end", "结束", "终止")
    pairs: list[tuple[float, float]] = []
    for rec in recs:
        low = {str(k).strip().lower(): v for k, v in rec.items()}
        a = next((low[k] for k in starts if k in low), None)
        b = next((low[k] for k in ends if k in low), None)
        if a is None or b is None:
            continue
        try:
            ts, _ = parse_time(a)
            te, _ = parse_time(b)
        except ValueError:
            continue
        pairs.append((ts, te))
    if not pairs:
        raise SystemExit(f"{path} 里没有可解析的 (start, end) 事件对")

    # 时间基准自适应：全是小于 1e6 的小数（约 11 天以内）视为「相对秒」，
    # 否则按绝对时间减去样本基准。避免把 20.0 秒当成 1970 年。
    relative = max(max(a, b) for a, b in pairs) < 1e6
    out: list[Interval] = []
    for ts, te in pairs:
        t0 = ts if relative else ts - t0_abs
        t1 = te if relative else te - t0_abs
        if t1 < t0:
            t0, t1 = t1, t0
        out.append(Interval(t0, t1, 0, 0))
    out.sort(key=lambda iv: iv.t0)
    return out


def _runs(mask: Sequence[bool], times: Sequence[float],
          dt_med: float) -> list[Interval]:
    """连续 True 段。段尾用「最后一个 True 样本 + 中位采样间隔」补齐。"""
    out: list[Interval] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            t1 = times[i - 1] + dt_med
            out.append(Interval(times[start], t1, start, i - 1))
            start = None
    if start is not None:
        out.append(Interval(times[start], times[-1] + dt_med, start, len(mask) - 1))
    return out


def detect_prob(gap_s: float, dt_s: float, mech: str) -> float:
    """一个时长 ``gap_s`` 的空洞被采样漏掉的概率之补（即检出概率）。

    两种检出机制，漏检概率不同，不能混用同一个系数：

    ``value`` —— 设备仍在输出，只是速率归 0 或 C/N0 跌破门限。判定要求
        「≥2 个连续不可服务样本」（单点抖动算丢样），因此空洞必须长到能
        罩住两个相邻采样时刻。均匀随机相位下 P ≈ clip(gap/dt − 1, 0, 1)：
        gap = dt 时必然只罩住 1 个点，P = 0；gap ≥ 2·dt 时 P = 1。

    ``gap``   —— 设备断链期间整个停止输出，靠「到达间隔异常」检出。只要
        有一个应到样本落在空洞内即可，P ≈ clip(gap/dt, 0, 1)：门槛比上面
        低一倍，这也是为什么「让采集脚本记录到达时刻」能显著提高精度。

    两者都是均匀相位下的期望值。若设备把重配特意排在采样间隙，真实漏检
    只会更多，不会更少——所以据此得到的次数是**下界性质的估计**。
    """
    if dt_s <= 0:
        return 1.0
    ratio = gap_s / dt_s
    p = ratio - 1.0 if mech == "value" else ratio
    return max(0.0, min(1.0, p))


def required_hz(gap_ms: float, mech: str, target: float = 0.8) -> float | None:
    """要在 ``target`` 概率上检出 ``gap_ms`` 的空洞，采样率至少要多高。"""
    if gap_ms <= 0:
        return None
    factor = target + 1.0 if mech == "value" else target
    if factor <= 0:
        return None
    return factor * 1000.0 / gap_ms


def switch_estimate(outages: Sequence[Interval], dt_s: float,
                    assumed_ms: tuple[float, float] | None,
                    mech: str, obs_ok: bool = True) -> dict[str, Any]:
    """无波束号时，由「检出的空洞数」反推切换次数（估计，不是实测）。

    只做一件事：把漏检折算回去。前提假设必须写在报表里，否则这个数字
    不能引用——① 每次切换都造成一次中断；② 中断时长落在给定的区间内；
    ③ 采样相位与切换时刻互不相关。
    """
    n = len(outages)
    out: dict[str, Any] = {
        "n_obs": n, "mech": mech, "assumed_ms": None, "basis": "",
        "p_mean": None, "p_min": None, "p_max": None,
        "n_est": None, "n_est_lo": None, "n_est_hi": None, "note": "",
    }
    if n == 0:
        out["note"] = "过境内未检出任何空洞，切换次数只能记为「≥0」，无法外推"
        return out

    if assumed_ms:
        lo_ms, hi_ms = assumed_ms
        out["basis"] = "命令行给定的中断时长假设"
    elif n >= 5 and obs_ok:
        obs = sorted(iv.dur * 1000.0 for iv in outages)
        lo_ms = percentile(obs, 10) or obs[0]
        hi_ms = percentile(obs, 90) or obs[-1]
        out["basis"] = "以本次实测空洞时长的 P10–P90 为参照"
    elif n >= 5:
        out["note"] = ("本次连中断时长都测不准（采样周期不小于中断量级），"
                       "不能拿实测空洞反推次数；用 --gap-range 指定预期"
                       "中断区间后再算")
        return out
    else:
        out["note"] = (f"只检出 {n} 个空洞，不足以估计其真实时长分布；"
                       f"用 --gap-range 指定预期中断区间后再算")
        return out

    lo_ms, hi_ms = max(lo_ms, 1e-3), max(hi_ms, lo_ms + 1e-3)
    out["assumed_ms"] = [round(lo_ms, 1), round(hi_ms, 1)]

    samples_ = 41
    ps = [detect_prob(lo_ms / 1000.0 + (hi_ms - lo_ms) / 1000.0 * k / (samples_ - 1),
                      dt_s, mech) for k in range(samples_)]
    p_mean = sum(ps) / len(ps)
    p_min, p_max = min(ps), max(ps)
    out["p_mean"] = p_mean
    out["p_min"] = p_min
    out["p_max"] = p_max

    if p_mean <= 0.05:
        out["note"] = (f"空洞时长（{lo_ms:.0f}–{hi_ms:.0f} ms）与采样周期"
                       f"（{dt_s * 1000:.0f} ms）同量级或更短，检出概率仅 "
                       f"{p_mean * 100:.0f}%，当前采样率无法外推切换次数；"
                       f"实测值 {n} 次只能作为下界")
        return out

    out["n_est"] = n / p_mean
    out["n_est_lo"] = n / p_max if p_max > 0 else None
    out["n_est_hi"] = n / p_min if p_min > 0 else None
    if p_mean >= 0.98:
        out["note"] = "采样率足以全部检出，折算值等于实测值（没有漏检需要补）"
    else:
        out["note"] = (f"检出概率均值 {p_mean * 100:.0f}%（{p_min * 100:.0f}–"
                       f"{p_max * 100:.0f}%），故真实次数估计为实测数的 "
                       f"{1 / p_mean:.1f} 倍")
    return out


def analyze(samples: Sequence[Sample], cfg: ProbeConfig,
            events: Sequence[Interval] | None = None) -> dict[str, Any]:
    """对观测序列做事件识别，返回结构化的测量结果。

    ``events`` 若给出（设备事件日志），中断统计以它为准——轮询采样只能
    给出采样间隔量级的分辨率，事件日志才是毫秒级中断的正源。
    """
    if len(samples) < 3:
        raise SystemExit("样本太少（<3），无法分析")

    times = [s.t for s in samples]
    gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    gaps_pos = sorted(g for g in gaps if g > 0)
    dt_med = percentile(gaps_pos, 50) if gaps_pos else 1.0
    if not dt_med or dt_med <= 0:
        dt_med = 1.0
    # 间隔的稳健离散度：用 MAD 而不是标准差，避免空洞本身把尺度撑大。
    # 断流判据取「中位间隔 + max(绝对下限, k·σ)」——不能用「3×中位间隔」：
    # 采样 1 Hz 时一次 300 ms 断链只会让间隔从 1.00 s 变成 1.30 s，
    # 根本到不了 3 倍，反而全部漏掉。
    mad = percentile(sorted(abs(g - dt_med) for g in gaps_pos), 50) if gaps_pos else 0.0
    sigma = 1.4826 * (mad or 0.0)
    gap_excess = max(cfg.gap_min_ms / 1000.0, cfg.gap_sigma_k * sigma)


    # ---- 0. 无速率上报时，由 C/N0 门限反推档位 ---------------------------
    # 有些 modem 只报 C/N0，不报协商速率。此时档位不是实测值而是推导值，
    # 报表里必须标出来，否则「档位台阶」会被误当成设备真实状态。
    rate_derived = False
    if cfg.rate_from_cn0 and all(s.rate is None for s in samples):
        order = sorted(zip(cfg.tier_cn0_db, cfg.tiers_bps))
        for s in samples:
            if s.cn0 is None:
                continue
            tier = 0.0
            for lo, t_bps in order:
                if s.cn0 >= lo:
                    tier = float(t_bps)
            s.rate = tier
        rate_derived = True

    # ---- 1. 可服务状态 ---------------------------------------------------
    flags: list[bool] = []
    invalid = 0
    for s in samples:
        st = s.servable(cfg.cn0_floor)
        if st is None:
            invalid += 1
            flags.append(True if cfg.el_min_deg is None else
                         (s.el is not None and s.el >= cfg.el_min_deg))
        else:
            if cfg.el_min_deg is not None and s.el is not None:
                st = st and s.el >= cfg.el_min_deg
            flags.append(bool(st))

    served = _runs(flags, times, dt_med)
    served = [r for r in served if r.dur > 0]
    has_beam = any(s.beam is not None for s in samples)
    has_sat = any(s.sat is not None for s in samples)

    # 一次过境内会多次断链（切换/重配），断链本身不能把过境切成两段。
    # 合并规则：间隔 ≤ max_gap_s 且期间卫星标识未变 → 同一次过境。
    passes: list[Interval] = []
    for r in served:
        if passes:
            gap = r.t0 - passes[-1].t1
            sat_switched = False
            if has_sat:
                for k in range(max(passes[-1].i1 + 1, 1), min(r.i0 + 1, len(samples))):
                    a, b = samples[k - 1].sat, samples[k].sat
                    if a is not None and b is not None and a != b:
                        sat_switched = True
                        break
            if gap <= cfg.max_gap_s and not sat_switched:
                passes[-1] = Interval(passes[-1].t0, r.t1, passes[-1].i0, r.i1)
                continue
        passes.append(r)

    # 主过境 = 最长的一次；其余作为「分段过境」另列
    if not passes:
        raise SystemExit(
            "全程未检出可服务区间。检查 --cn0-floor 是否过高，"
            "或确认采集期间确实有卫星过境。")
    main = max(passes, key=lambda r: r.dur)
    sub_passes = [r for r in passes if r is not main]

    # ---- 2. 空洞识别 -----------------------------------------------------
    # 两类空洞都必须检：
    #   value —— 设备仍在输出，但速率归 0 / C/N0 跌破门限；
    #   gap   —— 设备在断链期间整个停止输出，样本表里只有「间隔突然拉长」。
    # 只按字段判会把 gap 型空洞算成连续可服务，中断次数恒为 0。在无波束号、
    # 无事件日志的现场，这是最容易出错、也最容易被当成"零中断"写进论文的地方。
    raw_holes: list[Interval] = []

    i = 0
    while i < len(samples):
        if flags[i]:
            i += 1
            continue
        j = i
        while j < len(samples) and not flags[j]:
            j += 1
        t0 = times[i - 1] + dt_med if i > 0 else times[i]
        t1 = (times[j - 1] + dt_med) if j < len(samples) else times[-1] + dt_med
        if t1 > t0:
            raw_holes.append(Interval(t0, t1, i, j - 1, mech="value",
                                      ms_hi=(t1 - t0) * 1000.0))
        i = j

    for k in range(len(samples) - 1):
        span = times[k + 1] - times[k]
        if span - dt_med <= gap_excess:
            continue
        t0 = times[k] + dt_med
        t1 = times[k + 1]
        if t1 > t0:
            # 丢掉了 n 个应到样本时，真实断链时长只被夹在
            # ((n−1)·P, (n+1)·P) 之间：不知道断链在最后一个应答之后多久
            # 才开始、在下一个应答之前多久就结束了。于是取
            #   下界 = 间隔 − 2P，上界 = 间隔，点估计 = 间隔 − P。
            # 采样周期远大于断链时长时下界为 0，即「时长不可测」。
            raw_holes.append(Interval(t0, t1, k, k + 1, mech="gap",
                                      ms_hi=(t1 - times[k]) * 1000.0,
                                      ms_lo=max(0.0, (t1 - times[k]) - 2.0 * dt_med) * 1000.0))
    raw_holes.sort(key=lambda h: h.t0)

    # 相邻两类空洞接在一起时（先字段归零、再断流）合并，否则会被重复计两次
    merged_holes: list[Interval] = []
    for h in raw_holes:
        if merged_holes and h.t0 - merged_holes[-1].t1 <= dt_med * 1.5:
            prev = merged_holes[-1]
            prev.ms_hi = max(prev.ms_hi or 0.0, h.ms_hi or 0.0)
            los = [v for v in (prev.ms_lo, h.ms_lo) if v is not None]
            prev.ms_lo = min(los) if los else None
            prev.t1 = max(prev.t1, h.t1)
            prev.i1 = max(prev.i1, h.i1)
            if prev.mech != h.mech:
                prev.mech = "mixed"
            continue
        merged_holes.append(Interval(h.t0, h.t1, h.i0, h.i1, mech=h.mech,
                                     ms_hi=h.ms_hi, ms_lo=h.ms_lo))

    outages: list[Interval] = []
    glitches: list[Interval] = []
    if events:
        for iv in events:
            if iv.t1 < main.t0 or iv.t0 > main.t1:
                continue
            a, b = max(iv.t0, main.t0), min(iv.t1, main.t1)
            clip = Interval(a, b, 0, 0, mech="event", ms_hi=(b - a) * 1000.0)
            if clip.dur * 1000.0 > cfg.min_outage_ms:
                outages.append(clip)
            else:
                glitches.append(clip)
        covered = [(iv.t0 - dt_med, iv.t1 + dt_med) for iv in outages]
    else:
        covered = []

    for h in merged_holes:
        a = max(h.t0, main.t0)
        b = min(h.t1, main.t1)
        if b <= a:
            continue
        if any(lo <= a and b <= hi for lo, hi in covered):
            continue
        iv = Interval(a, b, h.i0, h.i1, mech=h.mech, ms_hi=h.ms_hi, ms_lo=h.ms_lo)
        # 单个采样点的闪断是丢样，不是中断：浮点边界会让 1 个样本恰好
        # 在时长上「过线」。断流型空洞天然跨多个周期，不受这条限制。
        single = (h.mech == "value" and iv.dur <= dt_med * 1.5)
        if iv.dur * 1000.0 > cfg.min_outage_ms and not single:
            outages.append(iv)
        else:
            glitches.append(iv)
    outages.sort(key=lambda iv: iv.t0)

    # ---- 3. 波束 / 卫星切换（只统计主过境内部） --------------------------
    beam_changes: list[Event] = []
    sat_changes: list[Event] = []

    for i in range(max(main.i0, 1), main.i1 + 1):
        prev, cur = samples[i - 1], samples[i]
        if prev.beam is not None and cur.beam is not None and prev.beam != cur.beam:
            beam_changes.append(Event(cur.t, "beam", f"{prev.beam}→{cur.beam}"))
        if prev.sat is not None and cur.sat is not None and prev.sat != cur.sat:
            sat_changes.append(Event(cur.t, "sat", f"{prev.sat}→{cur.sat}"))

    # 中断是否发生在一次切换的邻域内（判定"中断由切换引起"）
    # 容差取 max(3 个采样间隔, 0.2 s)：切换与中断的先后次序由设备固件决定，
    # 采样点又与两者都不对齐，容差过紧会把真实的切换中断判成"孤立中断"。
    radius = max(cfg.switch_radius_s * dt_med, 0.2)
    for iv in outages:
        mid = 0.5 * (iv.t0 + iv.t1)
        near_beam = any(abs(e.t - mid) <= radius + 0.5 * iv.dur for e in beam_changes)
        near_sat = any(abs(e.t - mid) <= radius + 0.5 * iv.dur for e in sat_changes)
        iv.kind = ("beam" if near_beam else "") + ("sat" if near_sat else "") or "none"

    # ---- 4. 档位台阶（主过境内的净变化） ---------------------------------
    # 判据是「停留时长」而非「是否回到原档」：一次真实升降档必然停留
    # 若干秒，而抖动只是短于 min_dwell_s 的碎片段。先把速率序列切成
    # (档位, 起, 止) 的段，再把过短的段吸收掉，剩下的段边界才是净变化。
    tier_events: list[Event] = []
    raw_changes = 0
    runs: list[list[Any]] = []          # [tier, t_start, t_end]
    prev_tier: float | None = None
    for i in range(main.i0, main.i1 + 1):
        s = samples[i]
        if s.rate is None or s.rate <= 0:
            continue
        if prev_tier is None:
            runs.append([s.rate, s.t, s.t + dt_med])
        elif s.rate != prev_tier:
            raw_changes += 1
            runs.append([s.rate, s.t, s.t + dt_med])
        else:
            runs[-1][2] = s.t + dt_med
        prev_tier = s.rate

    # 吸收短段：反复删除时长 < min_dwell_s 的段，直到没有可删（最多 3 轮防振荡）
    changed = True
    guard = 0
    while changed and len(runs) > 1 and guard < 3:
        changed = False
        guard += 1
        kept: list[list[Any]] = []
        for seg in runs:
            if (seg[2] - seg[1]) < cfg.min_dwell_s and 0 < len(kept) and \
                    len(kept) < len(runs):
                kept[-1][2] = seg[2]           # 并入前一段
                changed = True
            else:
                kept.append(list(seg))
        runs = kept

    for k in range(1, len(runs)):
        frm, to = runs[k - 1][0], runs[k][0]
        if frm == to:
            continue
        tier_events.append(Event(runs[k][1], "up" if to > frm else "down",
                                 f"{frm:.0f}→{to:.0f}"))

    # ---- 5. 各档驻留（与上面的段划分同源，避免两处口径不一致）-----------
    tier_rows: list[dict[str, Any]] = []
    seg_by_tier: dict[float, list[float]] = {}
    for tier, t0, t1 in runs:
        seg_by_tier.setdefault(tier, []).append(max(t1 - t0, 0.0))

    total_served = sum(sum(v) for v in seg_by_tier.values())
    for tier in cfg.tiers_bps:
        segs = [d for d in seg_by_tier.get(tier, []) if d > 0]
        if not segs:
            continue
        tier_rows.append({
            "tier_bps": tier,
            "n_segments": len(segs),
            "total_s": sum(segs),
            "fraction": sum(segs) / total_served if total_served > 0 else None,
            "mean_s": sum(segs) / len(segs),
            "min_s": min(segs),
            "max_s": max(segs),
        })

    # ---- 6. 速率下界 -----------------------------------------------------
    rates = [s.rate for s in samples if s.rate is not None and s.rate > 0]
    floor_rate = min(rates) if rates else None
    floor_samples = [samples[i] for i in range(main.i0, main.i1 + 1)
                     if floor_rate is not None and samples[i].rate == floor_rate]
    floor_info: dict[str, Any] = {
        "rate_bps": floor_rate,
        "n_samples": len(floor_samples),
        "total_s": (len(floor_samples) * dt_med) if floor_samples else 0.0,
    }
    if floor_samples:
        cn0s = [s.cn0 for s in floor_samples if s.cn0 is not None]
        els = [s.el for s in floor_samples if s.el is not None]
        if cn0s:
            floor_info["cn0_min"] = min(cn0s)
            floor_info["cn0_max"] = max(cn0s)
            floor_info["cn0_mean"] = sum(cn0s) / len(cn0s)
        if els:
            floor_info["el_min"] = min(els)
            floor_info["el_mean"] = sum(els) / len(els)

    # ---- 7. 中断统计 -----------------------------------------------------
    # 采样周期远大于断链时长时，丢一个样本只能说明「断链落在 (0, 2P)」，
    # 究竟多少毫秒是测不出来的。这类空洞计入次数与占空比，但不进时长统计，
    # 否则会在报表里出现「单次中断 1000 ms」这种明显失真的数字。
    # 判据用「丢了几个样本」而不是毫秒差：丢 ≥3 个样本时区间宽度
    # 只占估计值的 2/(n+1) ≤ 50%，才谈得上是个数。
    def _measurable(iv: Interval) -> bool:
        if iv.mech != "gap":
            return True
        n_lost = int(round((iv.ms_hi or 0.0) / 1000.0 / dt_med)) - 1
        return n_lost >= 3

    duration_ok = [iv for iv in outages if _measurable(iv)]
    out_ms = [iv.dur * 1000.0 for iv in duration_ok]
    out_hi = [iv.ms_hi if iv.ms_hi is not None else iv.dur * 1000.0 for iv in outages]
    out_stat = stats(out_ms)
    n_gap = sum(1 for iv in outages if iv.mech == "gap")
    n_value = sum(1 for iv in outages if iv.mech == "value")
    outage_info = {
        "n": len(outages),
        "n_glitch": len(glitches),
        "n_undetermined": len(outages) - len(duration_ok),
        "glitch_ms_total": sum(iv.dur * 1000.0 for iv in glitches),
        "ms_min": out_stat["min"] if out_stat else None,
        "ms_max": out_stat["max"] if out_stat else None,
        "ms_mean": out_stat["mean"] if out_stat else None,
        "ms_std": out_stat["std"] if out_stat else None,
        "ms_median": out_stat["median"] if out_stat else None,
        "ms_p95": percentile(out_ms, 95),
        "ms_max_hi": max(out_hi) if out_hi else None,
        "total_s": sum(iv.dur for iv in outages),
        "duty": (sum(iv.dur for iv in outages) / main.dur) if main.dur > 0 else None,
        "total_hi_s": sum(out_hi) / 1000.0,
        "duty_hi": (sum(out_hi) / 1000.0 / main.dur) if main.dur > 0 else None,
        "n_gap": n_gap,
        "n_value": n_value,
        "n_with_beam": sum(1 for iv in outages if "beam" in iv.kind),
        "n_with_sat": sum(1 for iv in outages if "sat" in iv.kind),
        "n_isolated": sum(1 for iv in outages if iv.kind == "none"),
        "source": ("设备事件日志" if events else
                   ("数据流断流 + 字段归零" if n_gap and n_value else
                    "数据流断流（到达间隔）" if n_gap else
                    "字段归零（速率/C·N0）")),
        "items": [{"t0": iv.t0, "t1": iv.t1, "ms": iv.dur * 1000.0,
                   "ms_hi": iv.ms_hi if iv.ms_hi is not None else iv.dur * 1000.0,
                   "mech": iv.mech, "kind": iv.kind}
                  for iv in outages],
    }

    # ---- 8. 数据质量 -----------------------------------------------------
    span = times[-1] - times[0]
    non_monotonic = sum(1 for g in gaps if g < 0)
    dup = sum(1 for g in gaps if g == 0)
    missing_cn0 = sum(1 for s in samples if s.cn0 is None)
    missing_rate = sum(1 for s in samples if s.rate is None)
    quality = {
        "n": len(samples),
        "span_s": span,
        "dt_median_s": dt_med,
        "dt_max_s": max(gaps) if gaps else None,
        "hz_measured": (len(samples) - 1) / span if span > 0 else None,
        "non_monotonic": non_monotonic,
        "duplicate_t": dup,
        "invalid_samples": invalid,
        "missing_cn0": missing_cn0,
        "missing_rate": missing_rate,
        "cn0_floor": cfg.cn0_floor,
        "outage_resolution_ms": dt_med * 1000.0,
        "gap_thresh_ms": (dt_med + gap_excess) * 1000.0,
        "gap_excess_ms": gap_excess * 1000.0,
        "gap_sigma_ms": sigma * 1000.0,
        "rate_derived": rate_derived,
        # 采样盲区：一个 250 ms 的典型切换中断，在本次采样周期下被检出的
        # 概率。两个值都低于 0.5 时，本报告的「中断次数」实际上是盲的——
        # 0 次不能解读为「没有中断」。
        "detect_250ms": {
            "gap": detect_prob(0.250, dt_med, "gap"),
            "value": detect_prob(0.250, dt_med, "value"),
        },
    }

    # 无波束号时，切换次数只能由空洞数反推：先确定本次主要靠哪种机制检出，
    # 两种机制的漏检系数差一倍，用错会系统性低估一半。
    proxy_mech = "gap" if n_gap >= n_value else "value"
    proxy = switch_estimate(outages, dt_med, cfg.assumed_gap_ms, proxy_mech,
                            obs_ok=(outage_info["n_undetermined"] == 0))
    proxy["required_hz"] = [
        {"gap_ms": L, "hz_value": required_hz(L, "value"),
         "hz_gap": required_hz(L, "gap")} for L in (150.0, 250.0, 350.0)
    ]

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tool_version": __version__,
        "config": {
            "cn0_floor": cfg.cn0_floor,
            "tiers_bps": list(cfg.tiers_bps),
            "min_outage_ms": cfg.min_outage_ms,
            "min_dwell_s": cfg.min_dwell_s,
            "max_gap_s": cfg.max_gap_s,
            "el_min_deg": cfg.el_min_deg,
            "gap_min_ms": cfg.gap_min_ms,
            "gap_sigma_k": cfg.gap_sigma_k,
            "rate_from_cn0": cfg.rate_from_cn0,
            "assumed_gap_ms": list(cfg.assumed_gap_ms) if cfg.assumed_gap_ms else None,
        },
        "pass": {
            "duration_s": main.dur,
            "duration_min": main.dur / 60.0,
            "t_start_s": main.t0,
            "t_end_s": main.t1,
            "n_passes": len(passes),
            "sub_passes": [{"t0": r.t0, "t1": r.t1, "dur_s": r.dur} for r in sub_passes],
        },
        "switch": {
            "n_beam": len(beam_changes),
            "n_sat": len(sat_changes),
            "beam_available": has_beam,
            "sat_available": has_sat,
            "measurable": has_beam or has_sat,
            "mean_dwell_s": (main.dur / (len(beam_changes) + 1)) if beam_changes else None,
            "events": [{"t": e.t, "detail": e.detail} for e in beam_changes],
            "proxy": proxy,
        },
        "outage": outage_info,
        "tiers": {
            "rows": tier_rows,
            "transitions": [{"t": e.t, "direction": e.kind, "detail": e.detail}
                            for e in tier_events],
            "n_raw_changes": raw_changes,
            "n_net_changes": len(tier_events),
            "derived": rate_derived,
        },
        "floor": floor_info,
        "quality": quality,
        "total_served_s": total_served,
    }


# ==========================================================================
# 四、报表
# ==========================================================================

def _derived(result: dict[str, Any]) -> dict[str, Any]:
    """补几个报表要用的派生量（避免各输出格式重复算）。"""
    p, sw, ou, tr, fl, q = (result["pass"], result["switch"], result["outage"],
                            result["tiers"], result["floor"], result["quality"])
    tiers = result["config"]["tiers_bps"]
    lowest = tiers[0] if tiers else None
    d: dict[str, Any] = {
        "lowest_tier": lowest,
        "at_floor": (fl.get("rate_bps") is not None and lowest is not None
                     and fl["rate_bps"] <= lowest),
        # 过短观测的频率/驻留没有代表性（0.1 s 里切 3 次能算出上千次/分），
        # 低于一分钟一律不给比率，避免把测试数据当结论。
        "switch_per_min": (sw["n_beam"] / (p["duration_s"] / 60.0)
                           if sw["n_beam"] and p["duration_s"] >= 60.0 else None),
        "res_coarse": q["outage_resolution_ms"] and q["outage_resolution_ms"] > 50.0,
    }
    return d


def report_text(result: dict[str, Any], source_label: str = "",
                simulated: bool = False) -> str:
    p, sw, ou, tr, fl, q = (result["pass"], result["switch"], result["outage"],
                            result["tiers"], result["floor"], result["quality"])
    d = _derived(result)
    L: list[str] = []

    L.append(hr())
    title = "单星过境链路实测报告"
    if simulated:
        title += "   [SIMULATED · 合成样本，不得作为实测数据引用]"
    L.append(pad(title, 78, "center").rstrip())
    L.append(hr())
    if source_label:
        L.append(f"数据源    : {source_label}")
    L.append(f"生成时间  : {result['generated_at']}   工具版本 {result['tool_version']}")
    if simulated:
        L.append("数据性质  : 合成样本（demo 生成，用于验证工具链，非现场实测）")
    else:
        L.append("数据性质  : 现场采集原始观测（未经插值/拟合/平滑）")
    L.append("")

    # 零、能力矩阵
    L.append("零、本次能测到什么（先读这张表，再看下面的数字）")
    px = sw["proxy"]
    cap: list[list[str]] = [
        ["过境服务时长", "可测", "可服务区间首末",
         f"±{q['dt_median_s'] * 1000:.0f} ms（1 个采样间隔）"],
    ]
    if sw["measurable"]:
        cap.append(["星内波束切换次数", "可测", "设备上报 beam/cell 变化", "±1 次"])
    else:
        cap.append(["星内波束切换次数", "不可测",
                    "无 beam/cell 字段、无事件日志", "只能给下界 / 折算估计"])
    dq = q.get("detect_250ms") or {"gap": 1.0, "value": 1.0}
    blind = max(dq["gap"], dq["value"]) < 0.5
    if blind:
        cap.append(["中断次数", "不可测（采样盲区）", ou["source"],
                    f"250 ms 的空洞只有 {max(dq['gap'], dq['value']) * 100:.0f}% "
                    f"概率被检出，见第三节警示"])
    elif q["hz_measured"] and q["hz_measured"] < 19.5 and "事件" not in str(ou.get("source", "")):
        cap.append(["中断次数", "可测（下界）", ou["source"],
                    "短于采样周期的空洞会漏检，见第二节"])
    else:
        cap.append(["中断次数", "可测（下界）", ou["source"], "漏检部分不计入"])
    cap.append(["单次中断时长", "可测（区间）", "空洞起止",
                f"真值落在「净时长」与「上界」之间，宽 ±{q['dt_median_s'] * 1000:.0f} ms"])
    cap.append(["中断占空比", "可测", "累计中断 ÷ 过境时长", "偏低：漏检部分不计入"])
    tier_state = "推导" if tr.get("derived") else "可测"
    tier_way = "由 C·N0 门限反推" if tr.get("derived") else "设备上报速率字段"
    cap.append(["档位台阶 / 单档驻留", tier_state, tier_way,
                "推导值不是设备真实协商速率" if tr.get("derived") else "±1 个采样间隔"])
    cap.append(["可行性速率下界", tier_state, tier_way,
                "只有实测到才算下界" if not tr.get("derived") else "取决于门限表是否准确"])
    L.append(table(["目标量", "状态", "判定途径", "精度 / 限制"], cap,
                   ["left", "left", "left", "left"]))
    L.append("  可测 = 由原始观测直接判定；推导 = 由其他量换算，不是设备真实值；")
    L.append("  不可测 = 缺字段，任何数字都只能是带前提的推断。缺项汇总见第八节。")
    L.append("")

    # 一、过境
    L.append("一、过境与服务时长")
    rows = [
        ["连续可服务时长", f"{p['duration_s']:.1f} s", f"{p['duration_min']:.1f} min"],
        ["服务起止", f"{p['t_start_s']:.1f} → {p['t_end_s']:.1f} s", "相对首样本"],
        ["可服务段数", f"{p['n_passes']}", ">1 表示中途换星或长时间遮挡" if p["n_passes"] > 1 else "单段"],
    ]
    L.append(table(["量", "值", "备注"], rows, ["left", "right", "left"]))
    L.append(f"  判据：速率 > 0 且 C/N0 ≥ {q['cn0_floor']:.1f} dBHz；"
             f"断链 > {result['config']['max_gap_s']:.0f} s 才判为另一次过境。")
    if p["n_passes"] > 1:
        L.append("  其余段：" + ", ".join(
            f"{r['t0']:.1f}–{r['t1']:.1f}s ({r['dur_s']:.1f}s)" for r in p["sub_passes"]))
    L.append("")

    # 二、切换
    L.append("二、波束 / 卫星切换")
    too_short = p["duration_s"] < 60.0
    if sw["beam_available"]:
        rows = [
            ["波束标识变化", f"{sw['n_beam']} 次", "判定途径：设备上报 beam/cell 字段变化"],
            ["平均驻留", (fmt_s(sw["mean_dwell_s"], 2) + " s") if sw["mean_dwell_s"] else "-",
             "过境时长 ÷（切换次数+1），几何均值"],
            ["切换频率", (fmt_s(d["switch_per_min"], 2) + " 次/min")
             if d["switch_per_min"] else "-",
             "观测不足 1 min，不给比率" if too_short else ""],
            ["伴随切换的中断", f"{ou['n_with_beam']} / {ou['n']} 次", "中断窗口内确有波束变化"],
            ["未伴随切换的中断", f"{ou['n'] - ou['n_with_beam']} 次",
             "重配/遮挡/误码，非切换引起"],
        ]
        if sw["sat_available"]:
            rows.append(["星间切换（sat 变化）", f"{sw['n_sat']} 次", ""])
        L.append(table(["量", "值", "口径/备注"], rows, ["left", "right", "left"]))
        if too_short:
            L.append(f"  观测仅 {p['duration_s']:.1f} s，驻留与频率仅作链路连通性检查，"
                     f"不足以代表一次完整过境。")
    else:
        rows = [
            ["波束标识变化", "不可测", "设备不上报 beam/cell，也无事件日志"],
            ["中断事件次数（切换次数下界）", f"{ou['n']} 次",
             "每次切换必致中断；但中断也可由重配/遮挡引起"],
        ]
        if px.get("n_est") and px.get("p_mean") and px["p_mean"] >= 0.98:
            rows.append(["漏检折算后的切换次数", f"= {ou['n']} 次",
                         "采样率足以全部检出，实测值即估计值（无需补偿）"])
            rows.append(["平均驻留（按实测次数）",
                         f"{fmt_s(p['duration_s'] / (ou['n'] + 1), 2)} s",
                         "过境时长 ÷（中断次数+1）"])
        elif px.get("n_est"):
            lo, hi = px["assumed_ms"]
            rows.append(["漏检折算后的切换次数",
                         f"≈ {px['n_est']:.0f} 次",
                         f"区间 {px['n_est_lo']:.0f}–{px['n_est_hi']:.0f} 次"
                         f"（{px['basis']}：{lo:.0f}–{hi:.0f} ms）"])
            rows.append(["单个空洞的检出概率", f"{px['p_mean'] * 100:.0f}%",
                         f"采样 {q['dt_median_s'] * 1000:.0f} ms 下，约 "
                         f"{100 - px['p_mean'] * 100:.0f}% 的空洞被漏掉"])
            rows.append(["平均驻留（按估计次数）",
                         f"{fmt_s(p['duration_s'] / (px['n_est'] + 1), 2)} s",
                         "过境时长 ÷（估计次数+1）"])
        else:
            rows.append(["漏检折算后的切换次数", "不可给出", px["note"]])
        L.append(table(["量", "值", "口径/备注"], rows, ["left", "right", "left"]))
        L.append("  这份折算成立的前提（写进论文必须一并交代）：")
        L.append("    ① 每次切换至少造成一次可检出的中断；② 中断时长落在上面标注的区间内；")
        L.append("    ③ 采样相位与切换时刻互不相关。任一不成立，该值只能当下界。")
        L.append("  提高精度的三条路（代价从低到高）：")
        L.append("    1) 采集时记录「每行到达时刻」——断链期间输出停止本身成为事件，"
                 "漏检率从 (L/dt−1) 降到 L/dt；")
        req = "；".join(f"{x['gap_ms']:.0f} ms 需 {x['hz_gap']:.0f} Hz"
                       if px["mech"] == "gap" else
                       f"{x['gap_ms']:.0f} ms 需 {x['hz_value']:.0f} Hz"
                       for x in px["required_hz"])
        L.append(f"    2) 提高轮询率，80% 检出所需：{req}；")
        L.append("    3) 让 modem 输出当前波束号/小区号——这是唯一能直接测切换次数的办法。")
    L.append("")
    L.append("三、中断（切换/重配造成的服务空洞）")
    if ou["n"]:
        rows = [["中断次数", f"{ou['n']} 次",
                 f"≥ {result['config']['min_outage_ms']:.0f} ms 才计"]]
        if ou["ms_min"] is not None:
            rows.append(["单次时长",
                         f"{fmt_ms(ou['ms_min'])}／{fmt_ms(ou['ms_median'])}／"
                         f"{fmt_ms(ou['ms_max'])} ms", "最小／中位／最大"])
            rows.append(["P95", fmt_ms(ou["ms_p95"]) + " ms", "95% 的中断短于此值"])
            rows.append(["均值 ± 标准差",
                         f"{fmt_ms(ou['ms_mean'])} ± {fmt_ms(ou['ms_std'])} ms", ""])
        else:
            rows.append(["单次时长", "不可测",
                         f"只知「有 {ou['n']} 个应到样本没来」，"
                         f"真实时长夹在 0–{2 * q['dt_median_s'] * 1000:.0f} ms 之间"])
        rows.append(["累计中断 / 占空比",
                     f"{ou['total_s']:.2f} s / {fmt_pct(ou['duty'])}",
                     "按「间隔−1P」估，偏保守"])
        rows.append(["零星丢样", f"{ou['n_glitch']} 次 / {ou['glitch_ms_total']:.0f} ms",
                     f"< {result['config']['min_outage_ms']:.0f} ms，未计为中断"])
        if ou.get("n_undetermined"):
            rows.append(["其中时长不可测", f"{ou['n_undetermined']} 次",
                         "采样周期 ≥ 中断量级，这类只计数、不进时长统计"])
        if ou.get("n_gap"):
            rows.append(["时长上界（断流型）",
                         f"{ou['total_hi_s']:.2f} s 累计 / {fmt_pct(ou['duty_hi'])} 占空比",
                         "按「整段间隔」算，真值不会超过它"])
    else:
        rows = [["中断次数", "0 次", "过境内未检出服务空洞"],
                ["零星丢样", f"{ou['n_glitch']} 次 / {ou['glitch_ms_total']:.0f} ms", ""]]
    L.append(table(["量", "值", "口径/备注"], rows, ["left", "right", "left"]))
    L.append(f"  中断检测途径：{ou.get('source', '采样逐点检测')}"
             + ("（毫秒级可信）" if "事件" in str(ou.get("source", ""))
                else f"（分辨率 ≈ {q['dt_median_s'] * 1000:.0f} ms）"))
    if ou.get("n_gap"):
        L.append(f"  其中断流型 {ou['n_gap']} 次、字段归零型 {ou['n_value']} 次。"
                 f"断流型只能从「丢了几个应答」反推：真实时长夹在 (n−1)P 与 (n+1)P 之间"
                 f"（P 为采样周期），P 不显著小于中断时长时给不出毫秒数。")
    if ou.get("n_undetermined") and not blind:
        L.append(f"  另有 {ou['n_undetermined']} 次只丢了 1–2 个应答样本，只能把时长"
                 f"定在 2 个采样周期以内，故不进上面的时长分布；"
                 f"要逐条报毫秒数，轮询提到 20 Hz 以上。")
    if blind:
        need = required_hz(250.0, "gap", 0.8) or 5.0
        L.append("")
        L.append(f"  ⚠ 采样盲区：本次采样间隔 {q['dt_median_s'] * 1000:.0f} ms，"
                 f"而一次切换中断通常只有 150–350 ms。")
        L.append(f"    按断流机制算，250 ms 的中断只有 {dq['gap'] * 100:.0f}% 概率被采到；"
                 f"按字段机制算只有 {dq['value'] * 100:.0f}%。")
        L.append(f"    因此上面的「{ou['n']} 次」反映的主要是采样率下限，不是链路真实表现，"
                 f"不能据此写「中断很少」或「切换不频繁」。")
        L.append(f"    补救：轮询提到 ≥{need:.0f} Hz，或让采集端记录每行到达时刻"
                 f"（同一台设备、同一份数据即可，不必改固件）。")
    if d["res_coarse"] and not blind and "事件" not in str(ou.get("source", "")):
        L.append(f"  ⚠ 采样间隔 {q['dt_median_s'] * 1000:.0f} ms，中断时长的分辨率就是这个量级；"
                 f"要测准百毫秒级中断，需 ≥20 Hz 采样或设备事件日志（--events）。")
    L.append("")

    # 四、档位
    L.append("四、档位台阶（随仰角/信噪比调档）")
    trans = tr["transitions"]
    if trans:
        rows = []
        for e in trans:
            arrow = "↑" if e["direction"] == "up" else "↓"
            rows.append([f"{e['t']:.1f}", e["detail"].replace("→", f" {arrow} ")])
        L.append(table(["时刻 s", "档位变化 bps"], rows, ["right", "left"]))
    else:
        L.append("  全程未检出净调档（速率恒定或变化均被抖动合并窗口吸收）。")
    L.append(f"  原始速率变化 {tr['n_raw_changes']} 次，合并抖动后净变化 {tr['n_net_changes']} 次"
             f"（合并窗 {result['config']['min_dwell_s']:.1f} s）。")
    if tr.get("derived"):
        L.append("  ⚠ 设备未上报速率，以上档位由 C/N0 门限反推，属推导值："
                 "只能说明「按门限应有的档位」，不等于设备真实协商速率。")
    L.append("")

    # 五、驻留
    L.append("五、各档驻留时长")
    rows = []
    for r in tr["rows"]:
        rows.append([f"{r['tier_bps']:.0f}", str(r["n_segments"]),
                     f"{r['total_s']:.1f}", fmt_pct(r["fraction"], 1),
                     f"{r['mean_s']:.1f}", f"{r['min_s']:.1f}", f"{r['max_s']:.1f}"])
    if rows:
        L.append(table(["档位 bps", "段数", "总计 s", "占时比", "均值 s", "最短 s", "最长 s"],
                       rows, ["right"] * 7))
    else:
        L.append("  无有效速率样本，无法统计驻留。")
    L.append("")

    # 六、下界
    L.append("六、可行性速率下界")
    if fl.get("rate_bps") is not None:
        rows = [["实测最低档", f"{fl['rate_bps']:.0f} bps",
                 f"共 {fl['n_samples']} 个样本 / 约 {fl['total_s']:.1f} s"]]
        if "cn0_min" in fl:
            rows.append(["该档 C/N0 区间",
                         f"{fl['cn0_min']:.1f}–{fl.get('cn0_max', fl['cn0_min']):.1f} dBHz",
                         f"均值 {fl['cn0_mean']:.1f} dBHz"])
        if "el_min" in fl:
            rows.append(["该档最低仰角", f"{fl['el_min']:.1f}°", f"均值 {fl['el_mean']:.1f}°"])
        verdict = ("与标称最低档一致" if d["at_floor"]
                   else f"高于标称最低档 {d['lowest_tier']:.0f} bps → 本次过境未触及下界")
        rows.append(["与标称最低档对照", verdict, ""])
        L.append(table(["量", "值", "口径/备注"], rows, ["left", "right", "left"]))
    else:
        L.append("  无速率上报，无法测下界；改用 C/N0 门限反推最低档。")
    L.append("")

    # 七、质量
    L.append("七、数据质量（决定上面数字可信度）")
    rows = [
        ["样本数 / 时长", f"{q['n']} / {q['span_s']:.1f} s", ""],
        ["实测采样率", f"{fmt_s(q['hz_measured'], 2)} Hz", f"中位间隔 {q['dt_median_s'] * 1000:.1f} ms"],
        ["最大采样间隔", f"{fmt_s((q['dt_max_s'] or 0) * 1000, 0)} ms", "超过它的事件会被漏测"],
        ["时间戳非单调 / 重复", f"{q['non_monotonic']} / {q['duplicate_t']}", "应均为 0"],
        ["C/N0 缺失 / 速率缺失", f"{q['missing_cn0']} / {q['missing_rate']}", "缺失不插值"],
        ["无效样本", f"{q['invalid_samples']}", "两量皆缺或仰角不足"],
    ]
    L.append(table(["项", "值", "说明"], rows, ["left", "right", "left"]))
    L.append("")

    # 八、不可测量项
    L.append("八、本次不可测量的量（不要用别的量顶替）")
    gaps: list[str] = []
    if not sw["beam_available"]:
        gaps.append("星内波束切换次数：缺 beam/cell 上报 → 只能给下界与折算估计（第二节）")
    if not sw["sat_available"]:
        gaps.append("星间切换：缺 sat/svid 上报 → 换星时刻只能由断链时长间接判断（>"
                    f"{result['config']['max_gap_s']:.0f} s 视为另一次过境）")
    if q["hz_measured"] and q["hz_measured"] < 19.5 and "事件" not in str(ou.get("source", "")):
        gaps.append(f"毫秒级中断分布：采样仅 {q['hz_measured']:.1f} Hz（<20 Hz）→ "
                    f"只能给出 ≥{q['dt_median_s'] * 1000:.0f} ms 的空洞")
    if q["span_s"] < 86400:
        gaps.append("24 h 可见次数/占空比：观测不足 24 h，需多次过境分别测量后拼接")
    if not tr.get("derived") and q["missing_rate"] == q["n"]:
        gaps.append("档位与速率下界：全程无速率字段 → 用 --rate-from-cn0 可给推导值")
    if not gaps:
        gaps.append("无（本次观测已覆盖全部目标量）")
    for g in gaps:
        L.append(f"  · {g}")
    L.append("")
    L.append(hr())
    return "\n".join(L)


def report_markdown(result: dict[str, Any], source_label: str = "",
                    simulated: bool = False) -> str:
    p, sw, ou, tr, fl, q = (result["pass"], result["switch"], result["outage"],
                            result["tiers"], result["floor"], result["quality"])
    d = _derived(result)
    L: list[str] = []
    L.append(f"# 单星过境链路实测结果{'（合成样本）' if simulated else ''}")
    L.append("")
    L.append(f"- 数据源：`{source_label or '未标注'}`")
    L.append(f"- 生成时间：{result['generated_at']}（工具 v{result['tool_version']}）")
    L.append(f"- 判据：可服务 = 速率 > 0 且 C/N0 ≥ {q['cn0_floor']:.1f} dBHz；"
             f"中断 ≥ {result['config']['min_outage_ms']:.0f} ms 才计")
    if simulated:
        L.append("- **注意：本表由合成样本生成，仅用于验证工具链，不得作为实测数据引用。**")
    L.append("")

    L.append("## 表 0 能力矩阵（决定哪些数字可引用）")
    L.append("")
    px = sw["proxy"]
    L.append("| 目标量 | 状态 | 判定途径 | 精度 / 限制 |")
    L.append("|---|---|---|---|")
    L.append(f"| 过境服务时长 | 可测 | 可服务区间首末 | ±{q['dt_median_s'] * 1000:.0f} ms |")
    if sw["measurable"]:
        L.append("| 星内波束切换次数 | 可测 | beam/cell 变化 | ±1 次 |")
    else:
        L.append("| 星内波束切换次数 | **不可测** | 无 beam/cell、无事件日志 | 只能给下界/折算估计 |")
    dq = q.get("detect_250ms") or {"gap": 1.0, "value": 1.0}
    blind = max(dq["gap"], dq["value"]) < 0.5
    if blind:
        L.append(f"| 中断次数 | **不可测（采样盲区）** | {ou['source']} | "
                 f"250 ms 空洞仅 {max(dq['gap'], dq['value']) * 100:.0f}% 概率被检出 |")
    else:
        L.append(f"| 中断次数 | 可测（下界） | {ou['source']} | 短于采样周期的空洞会漏检 |")
    L.append(f"| 单次中断时长 | 可测（区间） | 空洞起止 | 净时长–上界，宽 ±"
             f"{q['dt_median_s'] * 1000:.0f} ms |")
    L.append(f"| 中断占空比 | 可测 | 累计 ÷ 过境时长 | 偏低（漏检不计） |")
    if tr.get("derived"):
        L.append("| 档位 / 驻留 / 速率下界 | 推导 | 由 C·N0 门限反推 | 非设备真实协商速率 |")
    else:
        L.append("| 档位 / 驻留 / 速率下界 | 可测 | 速率字段 | ±1 采样间隔 |")
    L.append("")

    L.append("## 表 1 过境与服务时长")
    L.append("")
    L.append("| 量 | 值 | 备注 |")
    L.append("|---|---:|---|")
    L.append(f"| 连续可服务时长 | **{p['duration_s']:.1f} s** | {p['duration_min']:.2f} min |")
    L.append(f"| 服务起止 | {p['t_start_s']:.1f} → {p['t_end_s']:.1f} s | 相对首样本 |")
    L.append(f"| 可服务段数 | {p['n_passes']} | |")
    L.append(f"| 采样率 | {fmt_s(q['hz_measured'], 2)} Hz | 中位间隔 {q['dt_median_s'] * 1000:.1f} ms |")
    L.append("")

    L.append("## 表 2 波束 / 卫星切换与中断")
    L.append("")
    L.append("| 量 | 值 | 备注 |")
    L.append("|---|---:|---|")
    if sw["beam_available"]:
        L.append(f"| 波束切换次数 | **{sw['n_beam']} 次** | 设备 beam/cell 字段变化 |")
        L.append(f"| 平均驻留 | {fmt_s(sw['mean_dwell_s'], 2)} s | 时长÷(次数+1) |")
        L.append(f"| 伴随切换的中断 | {ou['n_with_beam']} / {ou['n']} 次 | |")
    else:
        L.append("| 波束切换次数 | 不可测 | 缺 beam/cell 上报、无事件日志 |")
        L.append(f"| 中断次数（= 切换次数下界） | {ou['n']} 次 | 每次切换必致中断，反之不成立 |")
        if px.get("n_est") and px.get("p_mean") and px["p_mean"] >= 0.98:
            L.append(f"| 漏检折算后的切换次数 | = {ou['n']} 次 | 采样率足以全部检出 |")
        elif px.get("n_est"):
            lo, hi = px["assumed_ms"]
            L.append(f"| 漏检折算后的切换次数 | **≈ {px['n_est']:.0f} 次** "
                     f"| 区间 {px['n_est_lo']:.0f}–{px['n_est_hi']:.0f}；"
                     f"按 {px['basis']}（{lo:.0f}–{hi:.0f} ms），检出率 "
                     f"{px['p_mean'] * 100:.0f}% |")
            L.append(f"| 平均驻留（估计） | {p['duration_s'] / (px['n_est'] + 1):.2f} s "
                     f"| 过境时长 ÷（估计次数+1） |")
        else:
            L.append(f"| 漏检折算后的切换次数 | 不可给出 | {px['note']} |")
    if sw["sat_available"]:
        L.append(f"| 星间切换 | {sw['n_sat']} 次 | |")
    if ou["n"]:
        if sw["measurable"]:
            L.append(f"| 中断次数 | {ou['n']} 次 "
                     f"| ≥ {result['config']['min_outage_ms']:.0f} ms |")
        if ou["ms_min"] is not None:
            L.append(f"| 单次中断 | **{fmt_ms(ou['ms_min'])}–{fmt_ms(ou['ms_max'])} ms** "
                     f"| 中位 {fmt_ms(ou['ms_median'])} ms |")
        else:
            L.append(f"| 单次中断 | **不可测** | 只知丢了 {ou['n']} 个应到样本，"
                     f"真实时长夹在 0–{2 * q['dt_median_s'] * 1000:.0f} ms |")
        L.append(f"| 累计中断 / 占空比 | {ou['total_s']:.2f} s / {fmt_pct(ou['duty'])} "
                 f"| 按「间隔−1P」估，保守 |")
        if ou.get("n_undetermined"):
            L.append(f"| 其中时长不可测 | {ou['n_undetermined']} 次 | 只计数，不进时长统计 |")
        if ou.get("n_gap"):
            L.append(f"| 时长上界 | {ou['total_hi_s']:.2f} s / {fmt_pct(ou['duty_hi'])} "
                     f"| 断流型按整段间隔算 |")
    else:
        L.append("| 中断次数 | 0 | 未检出空洞 |")
    L.append(f"| 零星丢样 | {ou['n_glitch']} 次 / {ou['glitch_ms_total']:.0f} ms | 短于门限，未计 |")
    L.append("")
    if not sw["measurable"]:
        L.append("> 折算前提：① 每次切换至少造成一次可检出中断；② 中断时长落在上表区间；"
                 "③ 采样相位与切换时刻不相关。任一条不成立，该值只能当下界。")
        L.append("")
    if blind:
        need = required_hz(250.0, "gap", 0.8) or 5.0
        L.append(f"> ⚠ **采样盲区**：采样间隔 {q['dt_median_s'] * 1000:.0f} ms，"
                 f"而切换中断通常 150–350 ms，250 ms 的中断只有 "
                 f"{dq['gap'] * 100:.0f}%（断流机制）/{dq['value'] * 100:.0f}%"
                 f"（字段机制）概率被检出。上表的中断次数反映的是采样率下限，"
                 f"不能解读为链路真实中断很少。补救：轮询 ≥{need:.0f} Hz，"
                 f"或记录每行到达时刻。")
        L.append("")

    L.append("## 表 3 档位台阶与单档驻留")
    L.append("")
    if tr["transitions"]:
        L.append("| 时刻 s | 变化 bps | 方向 |")
        L.append("|---:|---:|---|")
        for e in tr["transitions"]:
            L.append(f"| {e['t']:.1f} | {e['detail']} | {'升' if e['direction'] == 'up' else '降'} |")
        L.append("")
    else:
        L.append("全程未检出净调档。")
        L.append("")
    if tr["rows"]:
        L.append("| 档位 bps | 段数 | 总计 s | 占时比 | 均值 s | 最短 s | 最长 s |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in tr["rows"]:
            L.append(f"| {r['tier_bps']:.0f} | {r['n_segments']} | {r['total_s']:.1f} "
                     f"| {fmt_pct(r['fraction'], 1)} | {r['mean_s']:.1f} "
                     f"| {r['min_s']:.1f} | {r['max_s']:.1f} |")
        L.append("")

    L.append("## 表 4 可行性速率下界")
    L.append("")
    if fl.get("rate_bps") is not None:
        L.append("| 量 | 值 |")
        L.append("|---|---:|")
        L.append(f"| 实测最低档 | **{fl['rate_bps']:.0f} bps** |")
        if "cn0_min" in fl:
            L.append(f"| 该档 C/N0 区间 | {fl['cn0_min']:.1f}–"
                     f"{fl.get('cn0_max', fl['cn0_min']):.1f} dBHz（均值 {fl['cn0_mean']:.1f}） |")
        if "el_min" in fl:
            L.append(f"| 该档最低仰角 | {fl['el_min']:.1f}° |")
        if d["at_floor"]:
            bottom = "与标称最低档一致（本次已触及下界）"
        else:
            bottom = "未触及（标称 %.0f bps）" % (d["lowest_tier"] or 0)
        L.append("| 与标称最低档对照 | " + bottom + " |")
    else:
        L.append("无速率上报，无法测下界。")
    L.append("")

    L.append("## 表 5 数据质量")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---:|")
    L.append(f"| 样本数 / 时长 | {q['n']} / {q['span_s']:.1f} s |")
    L.append(f"| 最大采样间隔 | {fmt_s((q['dt_max_s'] or 0) * 1000, 0)} ms |")
    L.append(f"| 时间戳非单调 / 重复 | {q['non_monotonic']} / {q['duplicate_t']} |")
    L.append(f"| C/N0 缺失 / 速率缺失 | {q['missing_cn0']} / {q['missing_rate']} |")
    L.append("")
    return "\n".join(L)


def write_csv_events(result: dict[str, Any], path: Path) -> None:
    """导出事件清单（中断 / 切换 / 调档），便于在 Excel 里核对。"""
    rows: list[dict[str, Any]] = []
    for e in result["switch"]["events"]:
        rows.append({"kind": "switch", "t_s": e["t"], "detail": e["detail"]})
    for e in result["tiers"]["transitions"]:
        rows.append({"kind": f"tier_{e['direction']}", "t_s": e["t"],
                     "detail": e["detail"]})
    rows.sort(key=lambda r: r["t_s"])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "t_s", "detail"])
        w.writeheader()
        w.writerows(rows)


# ==========================================================================
# 五、采集源
# ==========================================================================

class LineSource:
    """按行读取的抽象源。"""

    def open(self) -> None: ...
    def readline(self) -> str | None: ...
    def close(self) -> None: ...
    def describe(self) -> str:
        return self.__class__.__name__


class StdinSource(LineSource):
    def describe(self) -> str:
        return "stdin（外部管道喂入）"

    def readline(self) -> str | None:
        line = sys.stdin.readline()
        return line if line else None


class TcpSource(LineSource):
    def __init__(self, addr: str, timeout: float = 3.0):
        host, _, port = addr.rpartition(":")
        self.host, self.port = host, int(port)
        self.timeout = timeout
        self.sock: socket.socket | None = None
        self.buf = b""

    def open(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)

    def readline(self) -> str | None:
        assert self.sock is not None
        while b"\n" not in self.buf:
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                return ""                     # 本轮无数据，交给主循环继续
            except OSError:
                return None
            if not chunk:
                return None
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return line.decode("utf-8", "replace")

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def describe(self) -> str:
        return f"tcp {self.host}:{self.port}"


class UdpSource(LineSource):
    def __init__(self, addr: str):
        host, _, port = addr.rpartition(":")
        self.host, self.port = host, int(port)
        self.sock: socket.socket | None = None

    def open(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.host, self.port))
        self.sock.settimeout(3.0)

    def readline(self) -> str | None:
        assert self.sock is not None
        try:
            data, _ = self.sock.recvfrom(65535)
        except socket.timeout:
            return ""
        return data.decode("utf-8", "replace").splitlines()[0] if data else ""

    def close(self) -> None:
        if self.sock:
            self.sock.close()

    def describe(self) -> str:
        return f"udp {self.host}:{self.port}"


class SerialSource(LineSource):
    """串口。先发 --cmd 再读回。需 pyserial。"""

    def __init__(self, port: str, baud: int, cmds: Sequence[str] = (),
                 cmd_timeout: float = 0.4, terminator: str = "\r\n"):
        try:
            import serial  # noqa: F401
        except ImportError:
            raise SystemExit(
                "串口采集需要 pyserial：pip install pyserial\n"
                "（不想装依赖可改用 --source stdin，让别的程序把读数打到标准输入）")
        self.port, self.baud = port, baud
        self.cmds = list(cmds)
        self.cmd_timeout = cmd_timeout
        self.terminator = terminator
        self.ser = None

    def open(self) -> None:
        import serial
        self.ser = serial.Serial(self.port, self.baud, timeout=self.cmd_timeout)

    def readline(self) -> str | None:
        assert self.ser is not None
        if not self.cmds:                       # listen 模式：设备主动上报
            line = self.ser.readline().decode("utf-8", "replace").strip()
            return line or ""
        buf: list[str] = []
        for cmd in self.cmds:
            self.ser.reset_input_buffer()
            self.ser.write((cmd + self.terminator).encode())
            self.ser.flush()
            deadline = time.time() + self.cmd_timeout
            while time.time() < deadline:
                line = self.ser.readline().decode("utf-8", "replace").strip()
                if line:
                    buf.append(line)
                    break
        return " ".join(buf)

    def close(self) -> None:
        if self.ser:
            self.ser.close()

    def describe(self) -> str:
        return f"serial {self.port}@{self.baud}" + (f" cmds={','.join(self.cmds)}" if self.cmds else "")


class HttpSource(LineSource):
    def __init__(self, url: str, timeout: float = 3.0):
        self.url, self.timeout = url, timeout

    def open(self) -> None:
        pass

    def readline(self) -> str | None:
        try:
            with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except Exception as exc:      # 网络抖动不应中断整场采集
            return json.dumps({"_error": str(exc)})

    def describe(self) -> str:
        return f"http {self.url}"


def _dig(obj: Any, path: str) -> Any:
    """按 a.b.c 或 a[0].b 取值。"""
    cur = obj
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("["):
            idx = int(part[1:-1])
            if not isinstance(cur, (list, tuple)) or idx >= len(cur):
                return None
            cur = cur[idx]
        elif isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        else:
            return None
    return cur


def extract_from_payload(payload: str, args: argparse.Namespace) -> dict[str, Any] | None:
    """把一次读数转成标准样本字典；无法解析返回 None。"""
    text = payload.strip()
    if not text:
        return None

    rec: dict[str, Any] = {}

    # 优先按 JSON 解析（字段可用 --field 覆盖路径）
    obj: Any = None
    if text[:1] in "{[":
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None

    if isinstance(obj, dict):
        if "_error" in obj and len(obj) == 1:
            return None
        rec = dict(obj)
        for item in args.field or []:
            key, _, path = item.partition("=")
            val = _dig(obj, path or key)
            if val is not None:
                rec[key] = val
    else:
        # 文本行：用正则抽
        if args.json_line:
            try:
                rec = json.loads(text)
            except json.JSONDecodeError:
                return None
        else:
            # key=value / key:value；值可以是数字，也可以是无空白的标识符
            # （beam=B07、sat=S12 —— 这类值同样必须抽出来，否则切换不可测）
            pairs = re.findall(r"([A-Za-z_][\w\-/]*)\s*[:=]\s*(\"[^\"]*\"|'[^']*'|[^\s,;]+)",
                               text)
            rec = {k: (v[1:-1] if len(v) > 1 and v[0] == v[-1] and v[0] in "\"'" else v)
                   for k, v in pairs}
            if args.cn0_regex:
                m = re.search(args.cn0_regex, text)
                if m:
                    raw = float(m.group(1)) if m.groups() else float(m.group(0))
                    rec["cn0"] = raw * (args.cn0_scale or 1.0) + (args.cn0_offset or 0.0)
            if args.rate_regex:
                m = re.search(args.rate_regex, text)
                if m:
                    rec["rate"] = float(m.group(1)) * (args.rate_scale or 1.0)
            if args.el_regex:
                m = re.search(args.el_regex, text)
                if m:
                    rec["el"] = float(m.group(1)) if m.groups() else float(m.group(0))
            if args.beam_regex:
                m = re.search(args.beam_regex, text)
                if m:
                    rec["beam"] = m.group(1) if m.groups() else m.group(0)

    if not rec:
        return None
    # 不给时间戳就用本机时间
    if not any(k.lower() in ALIASES["t"] for k in rec):
        rec["time"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    return rec


# ==========================================================================
# 六、demo 合成样本（仅用于验证工具链）
# ==========================================================================

def make_demo(out: Path, hz: float = 20.0, seed: int = 20261116,
              peak_cn0: float = 56.2, el_min: float = 10.0,
              outage_ms: tuple[float, float] = (150.0, 350.0),
              beam_km: float = 100.0, with_beam: bool = True,
              stream_gap: bool = False, with_rate: bool = True) -> Path:
    """生成一段带已知真值的过境序列（合成）。

    物理形状（圆轨道几何 + 自由空间损耗）与项目口径一致，但**这是合成
    样本**：用于让别人在没有设备时先验证工具能不能正确测出已知的切换
    次数、中断时长与档位台阶。报表会强制标注 [SIMULATED]。

    ``with_beam=False`` 去掉 beam/sat 字段，``with_rate=False`` 去掉速率，
    ``stream_gap=True`` 让断链期间整行缺样（真机常见行为）——三者组合起来
    就复现了「只有 C/N0、没有波束号、没有事件日志」的最不利现场。
    """
    import random

    rng = random.Random(seed)
    re_km, alt_km = 6371.0, 600.0
    r_km = re_km + alt_km
    v_g = 7.0                      # km/s，典型 LEO 星下点速度
    freq_ghz = 2.0

    # 单星过境：地心角从 el_min 一侧扫到另一侧。
    # 由仰角反解地心角的标准式：γ = arccos(Re/r · cos E) − E
    gamma_max = (math.acos(re_km / r_km * math.cos(math.radians(el_min)))
                 - math.radians(el_min))
    t_half = gamma_max * re_km / v_g
    total = 2.0 * t_half

    def geometry(t: float) -> tuple[float, float]:
        """返回 (仰角°, 斜距 km)。"""
        frac = abs(t - t_half) / t_half if t_half > 0 else 1.0
        gamma = gamma_max * min(frac, 1.0)
        # 斜距
        d = math.sqrt(re_km ** 2 + r_km ** 2 - 2 * re_km * r_km * math.cos(gamma))
        # 仰角
        sin_el = (r_km * math.cos(gamma) - re_km) / max(d, 1e-6)
        el = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
        return el, d

    el90, d_min = geometry(t_half)
    fsl = lambda d: 32.44 + 20 * math.log10(freq_ghz) + 20 * math.log10(max(d, 1.0))
    cn0_atm = lambda el: 0.3 / (math.sin(math.radians(max(el, 0.5))) ** 0.55)

    tiers = (400.0, 600.0, 1200.0, 2400.0)
    thr_el = (10.0, 15.0, 25.0, 40.0)
    thr_cn0 = (45.0, 49.0, 52.0, 55.0)
    hyst_db, hyst_deg = 1.5, 2.0

    n = int(total * hz) + 1
    dt = total / max(n - 1, 1)
    beam_period = beam_km / v_g

    rows: list[dict[str, Any]] = []
    cur_tier = 0
    beam_idx = 0
    t0_epoch = datetime(2026, 11, 16, 12, 0, 0, tzinfo=timezone.utc).timestamp()

    # 预生成中断窗口
    outage_windows: list[tuple[float, float]] = []
    tt = beam_period
    while tt < total - 2.0:
        dur = rng.uniform(*outage_ms) / 1000.0
        outage_windows.append((tt, tt + dur))
        tt += beam_period
    # 额外注入一次"重配但未换波束"的中断
    extra = 0.5 * total
    outage_windows.append((extra, extra + 0.28))

    for i in range(n):
        t = i * dt
        el, d = geometry(t)
        cn0 = peak_cn0 - (fsl(d) - fsl(d_min)) - (cn0_atm(el) - cn0_atm(el90))
        cn0 += rng.gauss(0, 0.35)

        # 迟滞档位
        if el < thr_el[cur_tier] - hyst_deg or cn0 < thr_cn0[cur_tier] - hyst_db:
            while cur_tier > 0 and (el < thr_el[cur_tier] - hyst_deg
                                    or cn0 < thr_cn0[cur_tier] - hyst_db):
                cur_tier -= 1
        else:
            for j in range(len(tiers) - 1, cur_tier, -1):
                if el >= thr_el[j] + hyst_deg and cn0 >= thr_cn0[j] + hyst_db:
                    cur_tier = j
                    break

        idx = int(t / beam_period) if beam_period > 0 else 0
        in_outage = any(a <= t < b for a, b in outage_windows)
        if in_outage and stream_gap:
            continue            # 真机在断链期间整个停止应答
        rate = 0.0 if in_outage else tiers[cur_tier]

        row: dict[str, Any] = {
            "time": datetime.fromtimestamp(t0_epoch + t, timezone.utc)
                    .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "cn0": round(-1.0 if in_outage else cn0, 2),
            "el_deg": round(el, 2),
        }
        if with_rate:
            row["rate_bps"] = rate
        if with_beam:
            row["beam_id"] = f"B{(idx % 8) + 1:02d}"
            row["sat_id"] = "S12"
        rows.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("# 合成样本（demo），仅用于验证工具链，不得作为实测数据引用\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 同时输出真值事件表：用它走 --events 路径，可验证「事件驱动」比轮询
    # 采样精确（真值不受采样间隔量化影响）。
    ev_path = out.with_suffix(".events.csv")
    with ev_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end"])
        for a, b in sorted(outage_windows):
            fa = datetime.fromtimestamp(t0_epoch + a, timezone.utc)
            fb = datetime.fromtimestamp(t0_epoch + b, timezone.utc)
            w.writerow([fa.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                        fb.isoformat(timespec="milliseconds").replace("+00:00", "Z")])
    return out


# ==========================================================================
# 七、自检：注入已知真值，断言能测回来
# ==========================================================================

def selftest(verbose: bool = True) -> int:
    """构造已知真值的样本序列，验证分析器逐项测得准。"""
    failures: list[str] = []

    def check(name: str, got: Any, want: Any, tol: float = 0.0) -> None:
        if isinstance(want, bool) or isinstance(got, bool):
            ok = got == want
        elif isinstance(want, (int, float)) and isinstance(got, (int, float)):
            ok = abs(got - want) <= tol
        else:
            ok = got == want
        if verbose:
            mark = "OK  " if ok else "FAIL"
            print(f"  [{mark}] {name}: got={got} want={want}" + (f" ±{tol}" if tol else ""))
        if not ok:
            failures.append(name)

    dt = 0.05                     # 20 Hz
    t_end = 120.0
    samples: list[Sample] = []
    tiers = (400.0, 600.0, 1200.0, 2400.0)

    # 真值定义：0–5 前不服务，5–115 服务，115 后结束
    # 档位：5→40s:400, 40→70s:600, 70→100s:1200, 100→115s:400
    drops = [(20.0, 0.25), (50.0, 0.31), (60.0, 0.15), (105.0, 0.36)]
    flicker = (35.0, 0.02)         # 短于 50 ms，应记为丢样
    beam_period = 15.0

    n = int(t_end / dt) + 1
    for i in range(n):
        t = round(i * dt, 6)
        served = 5.0 <= t < 115.0
        rate = 0.0
        if served:
            if t < 40:
                rate = 400.0
            elif t < 70:
                rate = 600.0
            elif t < 100:
                rate = 1200.0
            else:
                rate = 400.0
        for t0, dur in drops:
            if t0 <= t < t0 + dur:
                rate = 0.0
        if flicker[0] <= t < flicker[0] + flicker[1]:
            rate = 0.0
        cn0 = 60.0 if rate > 0 else 30.0
        beam = f"B{int(t // beam_period) + 1:02d}" if served else "B01"
        samples.append(Sample(t=t, cn0=cn0, rate=rate, beam=beam, sat="S1",
                              el=50.0))

    cfg = ProbeConfig(min_outage_ms=50.0, min_dwell_s=1.0)
    res = analyze(samples, cfg)

    if verbose:
        print("自检 1/8：过境时长与边界")
    check("过境时长", round(res["pass"]["duration_s"], 2), 110.0, 0.05)
    check("可服务段数", res["pass"]["n_passes"], 1)

    if verbose:
        print("自检 2/8：中断识别")
    check("中断次数", res["outage"]["n"], len(drops))
    check("零星丢样次数", res["outage"]["n_glitch"], 1)
    exp_ms = sorted(d * 1000.0 for _, d in drops)
    check("中断最短(采样量化)", round(res["outage"]["ms_min"]), round(exp_ms[0]), 50.0)
    check("中断最长(采样量化)", round(res["outage"]["ms_max"]), round(exp_ms[-1]), 50.0)

    if verbose:
        print("自检 3/8：波束切换")
    check("波束切换次数", res["switch"]["n_beam"], int(110.0 / beam_period))
    dwell = res["switch"]["mean_dwell_s"]
    check("平均驻留", round(dwell, 3) if dwell else -1,
          round(110.0 / (int(110.0 / beam_period) + 1), 3), 0.02)

    if verbose:
        print("自检 4/8：档位台阶与驻留")
    check("净调档次数", res["tiers"]["n_net_changes"], 3)
    check("最低档", res["floor"]["rate_bps"], 400.0)
    seg_1200 = next((r for r in res["tiers"]["rows"] if r["tier_bps"] == 1200.0), None)
    check("1200 档单段时长", round(seg_1200["max_s"], 2) if seg_1200 else -1,
          30.0, 0.1)

    if verbose:
        print("自检 5/8：降级与容错")
    no_beam = [Sample(t=s.t, cn0=s.cn0, rate=s.rate, sat="S1", el=s.el)
               for s in samples]
    res2 = analyze(no_beam, cfg)
    check("缺 beam 时切换不可测", res2["switch"]["beam_available"], False)
    check("缺 beam 仍能测中断", res2["outage"]["n"], len(drops))
    dup = [Sample(t=s.t, cn0=s.cn0, rate=s.rate, beam=s.beam, sat="S1", el=s.el)
           for s in samples]
    dup[10] = Sample(t=dup[9].t, cn0=dup[9].cn0, rate=dup[9].rate,
                     beam=dup[9].beam, sat="S1", el=dup[9].el)
    res3 = analyze(dup, cfg)
    check("重复时间戳不改变过境时长", round(res3["pass"]["duration_s"], 1),
          round(res["pass"]["duration_s"], 1))

    if verbose:
        print("自检 6/8：数据流断流（设备断链时不输出）")
    # 现场最常见的情形：链路一断，modem 整个停止应答，样本表里没有任何
    # 「不可服务」样本，只有间隔突然拉长。若只按字段判，中断次数会恒为 0。
    holes = [(30.0, 0.40), (70.0, 0.25)]
    stream = []
    n_stream = int(115.0 / dt) + 1
    for i in range(n_stream):
        t = round(i * dt, 6)
        if not (5.0 <= t < 115.0):
            continue
        if any(a - 1e-9 <= t < a + w for a, w in holes):
            continue
        stream.append(Sample(t=t, cn0=60.0, rate=600.0, el=50.0))
    res4 = analyze(stream, ProbeConfig(min_outage_ms=50.0))
    check("断流型中断次数", res4["outage"]["n"], len(holes))
    check("断流型检出机制", res4["outage"]["source"], "数据流断流（到达间隔）")
    got_gap_ms = sorted(round(iv["ms"]) for iv in res4["outage"]["items"])
    check("断流型净时长(最短)", got_gap_ms[0], 250.0, 60.0)
    check("断流型上界(最长)", round(max(iv["ms_hi"] for iv in res4["outage"]["items"])),
          400.0, 60.0)

    if verbose:
        print("自检 7/8：无波束号下的切换折算")
    # 检出概率端点必须精确：value 型要 2 个样本，gap 型只要 1 个
    check("value 型 gap=1dt 必漏", round(detect_prob(0.05, 0.05, "value"), 3), 0.0)
    check("value 型 gap=2dt 必检出", round(detect_prob(0.10, 0.05, "value"), 3), 1.0)
    check("gap 型 gap=1dt 必检出", round(detect_prob(0.05, 0.05, "gap"), 3), 1.0)
    cfg_perfect = ProbeConfig(min_outage_ms=50.0, assumed_gap_ms=(350.0, 400.0))
    res5 = analyze(stream, cfg_perfect)
    check("折算(检出率100%)等于实测", round(res5["switch"]["proxy"]["n_est"] or -1),
          len(holes))
    cfg_loose = ProbeConfig(min_outage_ms=50.0, assumed_gap_ms=(150.0, 350.0))
    res6 = analyze(no_beam, cfg_loose)
    px6 = res6["switch"]["proxy"]
    check("折算值不小于实测值", (px6["n_est"] or 0) >= len(drops), True)
    check("折算区间方向正确",
          (px6["n_est_lo"] or 0) <= (px6["n_est"] or 0) <= (px6["n_est_hi"] or 0), True)

    if verbose:
        print("自检 8/8：无速率字段时由 C/N0 反推档位")
    graded = [Sample(t=float(i), cn0=v, el=50.0)
              for i, v in enumerate((46.0, 50.0, 53.0, 56.0, 55.0))]
    res7 = analyze(graded, ProbeConfig(rate_from_cn0=True))
    check("档位标记为推导", res7["tiers"]["derived"], True)
    check("推导档位序列", [r["tier_bps"] for r in res7["tiers"]["rows"]],
          [400.0, 600.0, 1200.0, 2400.0])
    # analyze 会就地补速率，必须重建样本再验「未开启时不伪造」
    graded2 = [Sample(t=float(i), cn0=v, el=50.0)
               for i, v in enumerate((46.0, 50.0, 53.0, 56.0, 55.0))]
    res8 = analyze(graded2, ProbeConfig(rate_from_cn0=False))
    check("不开启时不伪造速率", res8["floor"]["rate_bps"], None)

    if verbose:
        print()
        if failures:
            print(f"自检未通过 {len(failures)} 项：{', '.join(failures)}")
        else:
            print("自检全部通过：分析器在已知真值上无偏差（误差 ≤ 一个采样间隔）。")
    return 0 if not failures else 1


# ==========================================================================
# 八、采集主循环
# ==========================================================================

def build_source(args: argparse.Namespace) -> LineSource:
    if args.source == "stdin":
        return StdinSource()
    if args.source == "serial":
        if not args.port:
            raise SystemExit("--source serial 需要 --port")
        return SerialSource(args.port, args.baud, args.cmd or [],
                            args.cmd_timeout, args.terminator)
    if args.source == "tcp":
        if not args.addr:
            raise SystemExit("--source tcp 需要 --addr host:port")
        return TcpSource(args.addr, args.connect_timeout)
    if args.source == "udp":
        if not args.addr:
            raise SystemExit("--source udp 需要 --addr host:port")
        return UdpSource(args.addr)
    if args.source == "http":
        if not args.url:
            raise SystemExit("--source http 需要 --url")
        return HttpSource(args.url, args.connect_timeout)
    raise SystemExit(f"未知 source: {args.source}")


def cmd_run(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    source = build_source(args)
    out_path = Path(args.out) if args.out else Path(
        f"pass_{datetime.now():%Y%m%d_%H%M%S}.jsonl")

    print(hr())
    print(f"采集源   : {source.describe()}")
    print(f"采样目标 : {args.hz:.1f} Hz    输出: {out_path}")
    print(f"可服务判据: rate>0 且 C/N0 ≥ {cfg.cn0_floor:.1f} dBHz")
    print("Ctrl+C 结束采集并立即出报表" if not args.duration
          else f"计划采集 {args.duration:.0f} s 后自动出报表")
    print(hr())

    samples: list[Sample] = []
    t_start = time.time()
    t_first_sample: float | None = None
    n_bad = 0
    period = 1.0 / max(args.hz, 0.1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = out_path.open("a" if args.append else "w", encoding="utf-8")
    if not args.append:
        fh.write(f"# pass_measure v{__version__} source={source.describe()} "
                 f"start={datetime.now().isoformat(timespec='seconds')}\n")

    try:
        source.open()
        while True:
            if args.duration and time.time() - t_start >= args.duration:
                break
            tick = time.time()
            payload = source.readline()
            if payload is None:
                print("\n[来源已关闭]", file=sys.stderr)
                break
            rec = extract_from_payload(payload, args)
            if rec is None:
                n_bad += 1
                if args.verbose:
                    print(f"\n[丢弃] 无法解析: {payload[:80]!r}")
            else:
                norm = normalize_record(rec)
                if "t" not in norm:
                    norm["t"] = time.time()
                try:
                    epoch, raw_t = parse_time(norm["t"])
                except ValueError:
                    epoch, raw_t = time.time(), ""
                if t_first_sample is None:
                    t_first_sample = epoch
                s = Sample(
                    t=epoch - t_first_sample,
                    cn0=_to_float(norm.get("cn0")),
                    rate=_to_float(norm.get("rate")),
                    beam=None if norm.get("beam") in (None, "") else str(norm["beam"]).strip(),
                    sat=None if norm.get("sat") in (None, "") else str(norm["sat"]).strip(),
                    el=_to_float(norm.get("el")),
                    raw_t=raw_t,
                )
                samples.append(s)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()

                st = s.servable(cfg.cn0_floor)
                flag = "服务" if st else ("断链" if st is False else "无效")
                line = (f"\r[{s.t:8.1f}s] cn0={fmt_s(s.cn0, 2):>6} "
                        f"rate={fmt_s(s.rate, 0):>6} "
                        f"beam={s.beam or '-':>4} sat={s.sat or '-':>3} "
                        f"el={fmt_s(s.el, 1):>5}  {flag}  n={len(samples)}")
                sys.stdout.write(line)
                sys.stdout.flush()

            elapsed = time.time() - tick
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("\n[用户中断]")
    finally:
        fh.close()
        try:
            source.close()
        except Exception:
            pass

    print()
    if len(samples) < 3:
        print(f"样本不足（{len(samples)} 条），无法出报表。原始数据已存 {out_path}",
              file=sys.stderr)
        return 2

    result = analyze(samples, cfg)
    result["source"] = source.describe()
    print(report_text(result, source.describe()))

    json_path = Path(args.json) if args.json else out_path.with_suffix(".report.json")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    if args.md:
        Path(args.md).write_text(report_markdown(result, source.describe()),
                                 encoding="utf-8")
    if args.events_csv:
        write_csv_events(result, Path(args.events_csv))

    print(f"原始样本: {out_path}")
    print(f"结构化结果: {json_path}")
    if args.md:
        print(f"Markdown 表: {args.md}")
    if args.events_csv:
        print(f"事件清单: {args.events_csv}")
    if n_bad:
        print(f"[提示] 有 {n_bad} 条读数无法解析，已丢弃并计数。", file=sys.stderr)
    return 0


# ==========================================================================
# 九、CLI
# ==========================================================================

def config_from_args(args: argparse.Namespace) -> ProbeConfig:
    """把命令行参数收成一个判定配置（run / analyze 共用，避免两处口径漂移）。"""
    assumed = None
    rng = getattr(args, "gap_range", None)
    if rng:
        lo, hi = (min(rng), max(rng))
        assumed = (lo, hi)
    return ProbeConfig(
        cn0_floor=args.cn0_floor,
        tiers_bps=tuple(args.tiers),
        min_outage_ms=args.min_outage_ms,
        min_dwell_s=args.min_dwell_s,
        max_gap_s=args.max_gap_s,
        el_min_deg=args.el_min,
        gap_min_ms=float(getattr(args, "gap_min_ms", 100.0)),
        gap_sigma_k=float(getattr(args, "gap_k", 4.0)),
        rate_from_cn0=bool(getattr(args, "rate_from_cn0", False)),
        assumed_gap_ms=assumed,
    )


def cmd_analyze(args: argparse.Namespace) -> int:
    samples, t0_abs = load_samples(Path(args.input))
    ev_list = load_events(Path(args.events), t0_abs) if args.events else None
    cfg = config_from_args(args)
    result = analyze(samples, cfg, events=ev_list)
    label = args.label or str(args.input)
    result["source"] = label
    if ev_list:
        result["outage"]["source"] = f"设备事件日志 {args.events}"
    simulated = bool(args.simulated)

    print(report_text(result, label, simulated=simulated))

    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"结构化结果: {args.json}")
    if args.md:
        Path(args.md).write_text(report_markdown(result, label, simulated=simulated),
                                 encoding="utf-8")
        print(f"Markdown 表: {args.md}")
    if args.events_csv:
        write_csv_events(result, Path(args.events_csv))
        print(f"事件清单: {args.events_csv}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out = make_demo(Path(args.out), hz=args.hz, seed=args.seed,
                    peak_cn0=args.peak_cn0, el_min=args.el_min,
                    outage_ms=(args.outage_ms_min, args.outage_ms_max),
                    beam_km=args.beam_km, with_beam=not args.no_beam,
                    stream_gap=args.stream_gap, with_rate=not args.no_rate)
    print(f"已生成合成样本: {out}")
    print(f"真值事件表    : {out.with_suffix('.events.csv')}")
    print("接着运行：")
    name = Path(__file__).name
    print(f"  python {name} analyze {out} --simulated --md demo_report.md")
    print(f"  python {name} analyze {out} --simulated --events "
          f"{out.with_suffix('.events.csv')}"
          "   # 用真值事件测中断，精度不受采样量化限制")
    if args.no_beam and args.stream_gap:
        print("这份样本就是最不利现场（只有 C/N0、无波束号、无事件日志），"
              "对比上面两条命令的第二节即可看出差多少。")
    if args.no_rate:
        print(f"  样本不含速率字段，加 --rate-from-cn0 才会给出（推导的）档位：")
        print(f"  python {name} analyze {out} --simulated --rate-from-cn0")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pass_measure",
        description="单星过境链路实测：采集 → 事件识别 → 报表打印",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("四个子命令")[1].split("数据格式")[0] if __doc__ else None,
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cn0-floor", type=float, default=45.0,
                       help="可服务判定用的 C/N0 下限（dBHz），默认 45")
        p.add_argument("--tiers", type=float, nargs="+",
                       default=[400, 600, 1200, 2400], help="档位表（bps）")
        p.add_argument("--min-outage-ms", type=float, default=50.0,
                       help="短于此值的空洞记为零星丢样，默认 50 ms")
        p.add_argument("--min-dwell-s", type=float, default=1.0,
                       help="档位抖动合并窗，默认 1.0 s")
        p.add_argument("--max-gap-s", type=float, default=30.0,
                       help="断链超过此值判为另一次过境，默认 30 s")
        p.add_argument("--el-min", type=float, default=None,
                       help="额外仰角硬门限（度）；设备不上报仰角时无效")
        p.add_argument("--gap-min-ms", type=float, default=100.0,
                       help="间隔超出中位间隔多少毫秒才算「数据流断流」，默认 100 ms")
        p.add_argument("--gap-k", type=float, default=4.0,
                       help="上面这个门限同时取 k×σ（σ 由 MAD 估），默认 4；"
                            "轮询抖动大就调高，想更灵敏就调低")
        p.add_argument("--rate-from-cn0", action="store_true",
                       help="设备不报速率时，用 C/N0 门限反推档位（结果标记为推导值）")
        p.add_argument("--gap-range", type=float, nargs=2, metavar=("LO_MS", "HI_MS"),
                       default=None,
                       help="无波束号时折算切换次数所用的中断时长假设，"
                            "如 --gap-range 150 350；不给则按实测空洞 P10–P90 取")

    p_run = sub.add_parser("run", help="现场采集并实时打印，结束即出报表")
    p_run.add_argument("--source", required=True,
                       choices=["stdin", "serial", "tcp", "udp", "http"])
    p_run.add_argument("--hz", type=float, default=10.0, help="轮询频率，默认 10 Hz")
    p_run.add_argument("--duration", type=float, default=None, help="采集时长（秒）")
    p_run.add_argument("--out", default=None, help="原始样本输出（jsonl）")
    p_run.add_argument("--append", action="store_true", help="追加而非覆盖")
    p_run.add_argument("--json", default=None, help="结构化结果输出路径")
    p_run.add_argument("--md", default=None, help="Markdown 表输出路径")
    p_run.add_argument("--events-csv", default=None, help="事件清单 CSV 输出路径")
    p_run.add_argument("--port", default=None, help="串口名，如 COM3 或 /dev/ttyUSB0")
    p_run.add_argument("--baud", type=int, default=115200)
    p_run.add_argument("--cmd", action="append", default=[], help="串口查询命令，可重复")
    p_run.add_argument("--cmd-timeout", type=float, default=0.4)
    p_run.add_argument("--terminator", default="\r\n", help="命令结束符")
    p_run.add_argument("--addr", default=None, help="tcp/udp 的 host:port")
    p_run.add_argument("--url", default=None, help="http 状态接口")
    p_run.add_argument("--connect-timeout", type=float, default=3.0)
    p_run.add_argument("--field", action="append", default=[],
                       help="JSON 字段映射，如 --field cn0=data.cn0；可重复")
    p_run.add_argument("--cn0-regex", default=None, help="从文本行抽取 C/N0 的正则（第1组或整体）")
    p_run.add_argument("--cn0-scale", type=float, default=None,
                       help="C/N0 线性变换系数（如 CSQ 的 0.2）")
    p_run.add_argument("--cn0-offset", type=float, default=None)
    p_run.add_argument("--rate-regex", default=None)
    p_run.add_argument("--rate-scale", type=float, default=None,
                       help="速率换算（如上报 kbps 时给 1000）")
    p_run.add_argument("--el-regex", default=None)
    p_run.add_argument("--beam-regex", default=None)
    p_run.add_argument("--json-line", action="store_true",
                       help="文本行强制按 JSON 解析")
    p_run.add_argument("--verbose", action="store_true")
    add_common(p_run)
    p_run.set_defaults(func=cmd_run)

    p_an = sub.add_parser("analyze", help="离线复算已有日志")
    p_an.add_argument("input", help="jsonl / json / csv 文件")
    p_an.add_argument("--events", default=None,
                      help="设备事件日志（csv/jsonl，含 start/end 时间），用于毫秒级中断")
    p_an.add_argument("--json", default=None)
    p_an.add_argument("--md", default=None)
    p_an.add_argument("--events-csv", default=None)
    p_an.add_argument("--label", default=None, help="报表里的数据源标签")
    p_an.add_argument("--simulated", action="store_true",
                      help="标注为合成样本（demo 数据务必带上）")
    add_common(p_an)
    p_an.set_defaults(func=cmd_analyze)

    p_demo = sub.add_parser("demo", help="生成合成样本（验证工具链）")
    p_demo.add_argument("--out", default="demo_pass.jsonl")
    p_demo.add_argument("--hz", type=float, default=20.0)
    p_demo.add_argument("--seed", type=int, default=20261116)
    p_demo.add_argument("--peak-cn0", type=float, default=56.2)
    p_demo.add_argument("--el-min", type=float, default=10.0)
    p_demo.add_argument("--outage-ms-min", type=float, default=150.0)
    p_demo.add_argument("--outage-ms-max", type=float, default=350.0)
    p_demo.add_argument("--beam-km", type=float, default=100.0)
    p_demo.add_argument("--no-beam", action="store_true",
                        help="不输出 beam/sat 字段（模拟无波束号的设备）")
    p_demo.add_argument("--stream-gap", action="store_true",
                        help="断链期间整行缺样（模拟真机停止应答的行为）")
    p_demo.add_argument("--no-rate", action="store_true",
                        help="不输出速率字段（配 --rate-from-cn0 使用）")
    p_demo.set_defaults(func=cmd_demo)

    p_st = sub.add_parser("selftest", help="注入已知真值验证分析器")
    p_st.add_argument("--quiet", action="store_true")
    p_st.set_defaults(func=lambda a: selftest(not a.quiet))

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\n已中止。")
        return 130
    except Exception as exc:
        print(f"\n[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
