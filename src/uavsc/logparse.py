"""MAVLink 日志解析（W1.2）。

对应开题报告第二章第（三）节的数据来源："核心数据来源为公开飞行日志与自采仿真
数据，不涉及敏感运控数据"。本模块只做**只读解析**，不修改任何源文件。

支持格式
--------
``.tlog`` / ``.bin`` / ``.ulg``
    ArduPilot / PX4 飞行日志，经 ``pymavlink.mavutil`` 解析。
``.mavlink``
    裸 MAVLink v1/v2 字节流（PX4 SITL 录制、或 :mod:`scripts.make_synth_log`
    生成的合成流）。该格式无外层帧头，须用方言类的 ``parse_buffer`` 逐段
    消费，不能走 ``mavutil``——``mavutil`` 会按历史遥测文本格式解析而报 BAD_DATA。

三类业务报文的识别口径
--------------------
对应开题报告表 1：

* 任务级指令（c）—— ``COMMAND_LONG`` / ``COMMAND_INT`` / ``COMMAND_ACK`` /
  ``SET_POSITION_TARGET_*`` / ``MISSION_ITEM`` / ``MANUAL_CONTROL``
* 监管报送与遥测（s）—— ``HEARTBEAT`` / ``GLOBAL_POSITION_INT`` /
  ``VFR_HUD`` / ``SYS_STATUS`` / ``BATTERY_STATUS`` / ``LINK_NODE_STATUS`` /
  ``GPS_RAW_INT`` / ``ATTITUDE`` / ``RC_CHANNELS`` 等
* 任务载荷语义（t）—— ``OBJECT_TRACK`` / ``NAMED_VALUE_*`` /
  ``MISSION_CURRENT`` / ``FENCE_STATUS`` / ``TERRAIN_REPORT`` 等

分类逻辑集中在 :data:`MSG_CLASS_MAP`，增删报文类型只改这一处。
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink2

# ---- 报文 → 业务类别映射（单一数据源）----------------------------------
MSG_CLASS_MAP: dict[str, str] = {}

for _m in ("COMMAND_LONG", "COMMAND_INT", "COMMAND_ACK",
           "SET_POSITION_TARGET_LOCAL_NED", "SET_POSITION_TARGET_GLOBAL_INT",
           "SET_ATTITUDE_TARGET", "MISSION_ITEM", "MISSION_ITEM_INT",
           "MISSION_CURRENT", "MISSION_ACK", "MISSION_COUNT",
           "MISSION_REQUEST", "MISSION_SET_CURRENT", "MANUAL_CONTROL"):
    MSG_CLASS_MAP[_m] = "c"

for _m in ("HEARTBEAT", "GLOBAL_POSITION_INT", "GLOBAL_POSITION_INT_COV",
           "LOCAL_POSITION_NED", "VFR_HUD", "SYS_STATUS", "BATTERY_STATUS",
           "BATTERY_STATUS2", "LINK_NODE_STATUS", "GPS_RAW_INT", "GPS_STATUS",
           "ATTITUDE", "ATTITUDE_QUATERNION", "RC_CHANNELS", "RC_CHANNELS_RAW",
           "STATUSTEXT", "PROTOCOL_VERSION", "HOME_POSITION",
           "SERVO_OUTPUT_RAW", "WIND", "SYSTEM_TIME", "POWER_STATUS",
           "VIBRATION", "ESTIMATOR_STATUS", "RANGEFINDER", "LANDING_TARGET"):
    MSG_CLASS_MAP[_m] = "s"

for _m in ("OBJECT_TRACK", "MISSION_ITEM_REACHED", "FENCE_STATUS",
           "TERRAIN_REPORT", "TERRAIN_CHECK", "EXTENDED_SYS_STATE",
           "CAMERA_TRIGGER", "COLLISION", "OBSTACLE_DISTANCE"):
    MSG_CLASS_MAP[_m] = "t"

#: 三类业务的中文名，与开题报告表 1 一致
CLASS_NAMES = {"c": "任务级指令", "s": "监管报送与遥测", "t": "任务载荷语义"}

#: MAVLink 内部字段，统计时须排除
IGNORED_FIELDS = frozenset({"_ext", "_extensions", "mavpackettype", "_len"})

#: 裸 ``.mavlink`` 流无时间戳时，用于铺时间轴的名义步长（秒）。
#: 取值与 :mod:`scripts.make_synth_log` 的发送节拍一致（1 kHz 定时器），
#: 故相对间隔与真实发送间隔一致，仅绝对时刻为相对值。
SYNTH_STEP_S = 0.001

#: MAVLink v2 最小帧长（STX + len + incompat + compat + seq + sysid + compid +
#: msgid + checksum，共 12 字节）。解析失败时按此步长跳过以保证推进。
_MIN_FRAME_LEN = 12


@dataclass
class MessageRecord:
    """单条解析后的报文记录。"""

    msgname: str
    biz_class: str
    timestamp_s: float
    payload_bytes: int
    field_count: int
    source: str = "tlog"
    fields: dict = field(default_factory=dict)


@dataclass
class LogStats:
    """单个日志文件的解析结果汇总。"""

    path: str
    fmt: str
    total_messages: int
    parsed_messages: int
    parse_failures: int
    per_class_counts: dict[str, int]
    per_msgname_counts: dict[str, int]
    msgname_fields: dict[str, list[str]]
    duration_s: float
    bytes_on_disk: int = 0
    records: list[MessageRecord] = field(default_factory=list)

    @property
    def parse_rate(self) -> float:
        return self.parsed_messages / self.total_messages if self.total_messages else 0.0

    @property
    def message_rate_hz(self) -> float:
        return self.parsed_messages / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def bit_rate_bps(self) -> float:
        """实测链路字节率——与 400 bps–2.4 kbps 档位对照的关键量。"""
        return self.bytes_on_disk * 8 / self.duration_s if self.duration_s > 0 else 0.0


def _classify(msgname: str) -> str:
    return MSG_CLASS_MAP.get(msgname, "other")


def _load_stamps(path: str | Path) -> Iterator[float]:
    """读取旁路时间轴 ``.stamps.csv``，逐条产出相对时刻（秒）。

    文件格式：首行表头 ``seq,t_rel_s,msgname``。按行序与解析出的消息一一对应。
    """
    import csv
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            try:
                yield float(row["t_rel_s"])
            except (KeyError, TypeError, ValueError):
                continue


def _iter_raw(path: Path, link_layer: str | None,
              synth_step_s: float = SYNTH_STEP_S) -> Iterator[tuple[object, float]]:
    """逐条产出 ``(MAVLink_message, timestamp_s)``（不含 BAD_DATA）。"""
    if path.suffix.lower() == ".mavlink":
        # 裸流：parse_buffer 在 robust_parsing 下返回列表（可能为空）。
        # 该格式无逐帧时间戳，按解析顺序以固定步长铺时间轴——
        # 这与合成日志/ SITL 录制的实际语义一致（发送侧本身就是定时器驱动）。
        reader = mavlink2.MAVLink(None)
        reader.robust_parsing = True
        with open(path, "rb") as fh:
            data = fh.read()
        i = 0
        n = len(data)
        seq = 0
        while i < n:
            out = reader.parse_buffer(data[i:])
            msgs = out if isinstance(out, list) else ([out] if out is not None else [])
            if not msgs:
                break
            for m in msgs:
                if m.get_type() == "BAD_DATA":
                    # 损坏帧：按 MAVLink v2 最小帧长跳过，避免死循环
                    i += _MIN_FRAME_LEN
                    continue
                yield m, seq * synth_step_s
                seq += 1
                # 注意：parse_buffer 一次会吃掉缓冲区中能解出的全部消息，
                # buf_index 不推进，必须按各消息的 msgbuf_len 累计游标。
                i += len(m.get_msgbuf())
        return

    kwargs: dict = {"robust_parsing": True}
    if link_layer:
        kwargs["link_layer"] = link_layer
    conn = mavutil.mavlink_connection(str(path), **kwargs)
    while True:
        msg = conn.recv_match()
        if msg is None:
            break
        if msg.get_type() == "BAD_DATA":
            continue
        yield msg, float(getattr(msg, "_timestamp", 0.0) or 0.0)


def parse_log(path: str | Path, link_layer: str | None = None,
              synth_step_s: float = SYNTH_STEP_S,
              keep_records: bool = False, max_records: int | None = None,
              stamps: str | Path | None = None) -> LogStats:
    """解析单个 MAVLink 日志并汇总统计。

    Parameters
    ----------
    path:
        日志文件路径。
    link_layer:
        ``.pcap`` 等需指定链路层（``mavlink`` / ``udp`` / ``serial``）。
    synth_step_s:
        裸 ``.mavlink`` 流在无 ``stamps`` 旁路时用于铺时间轴的名义步长。
    keep_records:
        是否保留逐条记录。字段级冗余度分析（W1.3/1.4）需置 ``True``。
    max_records:
        仅保留前 N 条记录，用于大文件快速抽样。
    stamps:
        ``.stamps.csv`` 旁路时间轴（由 :mod:`scripts.make_synth_log` 生成）。
        提供时以其为准——裸 MAVLink 帧本身不携带时间戳，只有旁路才能给出
        真实的报文间隔，进而统计出各类业务的实际频次。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"日志不存在：{path}")

    per_class: collections.Counter = collections.Counter()
    per_msg: collections.Counter = collections.Counter()
    msg_fields: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    records: list[MessageRecord] = []
    total = parsed = 0
    t_first: float | None = None
    t_last: float | None = None

    stamp_iter = _load_stamps(stamps) if stamps else None

    try:
        for msg, t in _iter_raw(path, link_layer, synth_step_s):
            if stamp_iter is not None:
                t = next(stamp_iter, t)
            total += 1
            msgname = msg.get_type()
            cls = _classify(msgname)
            parsed += 1
            per_class[cls] += 1
            per_msg[msgname] += 1
            payload = msg.get_payload() or b""
            fmap = {k: v for k, v in msg.to_dict().items()
                    if k not in IGNORED_FIELDS and not k.startswith("_")}
            for k in fmap:
                msg_fields[msgname][k] += 1
            if t:
                t_first = t if t_first is None else min(t_first, t)
                t_last = t if t_last is None else max(t_last, t)
            if keep_records and (max_records is None or len(records) < max_records):
                records.append(MessageRecord(msgname, cls, t, len(payload),
                                             len(fmap), path.suffix.lstrip("."), fmap))
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] {path.name} 解析中断：{type(exc).__name__}: {exc}")

    duration = (t_last - t_first) if (t_first is not None and t_last is not None) else 0.0

    return LogStats(
        path=str(path),
        fmt=path.suffix.lstrip("."),
        total_messages=total,
        parsed_messages=parsed,
        parse_failures=0,
        per_class_counts=dict(per_class),
        per_msgname_counts=dict(per_msg),
        msgname_fields={k: [f for f, _ in c.most_common()] for k, c in msg_fields.items()},
        duration_s=duration,
        bytes_on_disk=path.stat().st_size,
        records=records,
    )


def parse_many(paths, **kw) -> list[LogStats]:
    """批量解析，逐文件容错。"""
    out = []
    for p in paths:
        try:
            out.append(parse_log(p, **kw))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 跳过 {p}：{type(exc).__name__}: {exc}")
    return out


def payload_bits_estimate(record: MessageRecord) -> int:
    """按字段数据类型估算净荷位数。

    仅用于**没有真实 payload 字节数**的场合；有真实 payload 时应直接用
    ``record.payload_bytes * 8``。
    """
    bits = 0
    for v in record.fields.values():
        if isinstance(v, bool):
            bits += 1
        elif isinstance(v, int):
            bits += 8 if -128 <= v <= 127 else (16 if -32768 <= v <= 32767 else 32)
        elif isinstance(v, float):
            bits += 32
        elif isinstance(v, (bytes, bytearray)):
            bits += len(v) * 8
        elif isinstance(v, str):
            bits += len(v.encode("utf-8", "ignore")) * 8
    return bits
