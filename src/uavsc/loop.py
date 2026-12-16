"""W3.2 双向链路闭环：指令下行 → 机载执行 → 状态回传 → 地面确认。

闭环链路只承载**任务级与监督级**控制（航点/模式与监管报送），
**不承载姿态/位置内环**——内环是机载闭环，从不上链（W1 已确立的口径）。

闭环周期受链路状态调制
----------------------
闭环周期 = 指令发出 → 地面收到"已执行"确认 的时间。它由三部分构成：

1. **L(t) 可用性**：a(t)=0 时下行发不出、上行收不到 → 指令排队、确认延迟；
2. **比特级时延**（W3.3）：调度周期 + HARQ 重传；
3. **语义失真**（W3.4）：航点被改写 → 机载飞到错误位置 → 确认点偏离。

链路取 W2 冻结件 ``lt_va0a3a2763825``，与 W4–W7 四组对照共享同一轨迹
（纪律一）。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from uavsc.channel.state import LinkStateProcess
from uavsc.distortion.bit_level import BitDistortionConfig, BitLevelDistorter
from uavsc.distortion.semantic_level import (SemanticDistortionConfig,
                                             SemanticDistorter)
from uavsc.onboard.extractor import SemanticExtractor
from uavsc.onboard.sources import MultiSourceState
from uavsc.sitl.bridge import SITLBridge, square_mission
from uavsc.shared.messages import SemanticMessage, make_waypoint

#: 默认链路冻结件
FROZEN_LT = "lt_va0a3a2763825.npz"

#: 监管报送必需字段数（经纬高 + 速度 3 + 姿态 3 + 电量），用于字段完整度
_REPORT_FIELDS = 10


@dataclass
class LoopConfig:
    """闭环配置。"""

    dt_s: float = 0.05
    comm_period_s: float = 20.0          # 地面下发指令周期
    telem_period_s: float = 1.0          # 上行遥测周期（s 类 1 Hz）
    confirm_tol_m: float = 30.0
    max_downlink_attempts: int = 6
    outage_gap_s: float = 5.0            # 判定"失联"的收报间隔阈值
    bit: BitDistortionConfig = field(default_factory=BitDistortionConfig)
    sem: SemanticDistortionConfig = field(
        default_factory=SemanticDistortionConfig)
    sem_downlink: tuple[str, ...] = ()   # 启用的下行语义失真
    sem_uplink: tuple[str, ...] = ()     # 启用的上行语义失真


def load_frozen_link(path: str | Path | None = None) -> dict:
    """加载 W2 冻结的 L(t)。"""
    p = Path(path) if path else (
        Path(__file__).resolve().parents[2] / "result" / "tables" / FROZEN_LT)
    return LinkStateProcess.load(p)


class ClosedLoop:
    """任务级双向链路闭环仿真。"""

    def __init__(self, link: dict, bridge: SITLBridge | None = None,
                 cfg: LoopConfig | None = None, seed: int = 0,
                 mission: list[tuple[float, float, float]] | None = None,
                 extractor: SemanticExtractor | None = None,
                 phi_map: dict[str, float] | None = None) -> None:
        self.link = link
        self.t_link = np.asarray(link["t_s"], dtype=np.float64)
        self.avail = np.asarray(link["available"], dtype=bool)
        self.rate = np.asarray(link["rate_bps"], dtype=np.float64)
        self.bridge = bridge or SITLBridge()
        self.cfg = cfg or LoopConfig()
        self.bit = BitLevelDistorter(self.cfg.bit, seed=seed)
        self.sem = SemanticDistorter(self.cfg.sem, seed=seed)
        # W3.6 端侧语义提炼钩子（None → 用 W3 原生遥测，行为与冻结版一致）
        self.extractor = extractor
        self.phi_map = dict(phi_map or {})
        self._telem_seq = 0
        if mission is None:
            apc = getattr(self.bridge.ap, "cfg", None)
            mission = square_mission(
                getattr(apc, "home_lat", 38.99),
                getattr(apc, "home_lon", 116.0),
                getattr(apc, "takeoff_alt_m", 120.0))
        self.mission = mission

    # ---- L(t) 取用 ------------------------------------------------------
    def link_at(self, t: float) -> tuple[bool, float]:
        i = int(np.searchsorted(self.t_link, t, side="right")) - 1
        i = max(0, min(i, self.t_link.size - 1))
        return bool(self.avail[i]), float(self.rate[i])

    # ---- 运行 -----------------------------------------------------------
    def run(self, duration_s: float | None = None) -> dict:
        cfg = self.cfg
        dt = cfg.dt_s
        duration = (duration_s if duration_s is not None
                    else float(self.t_link[-1]))
        ap = self.bridge.ap
        ap.apply([SemanticMessage("c", "MODE", 0.0, 0, 20,
                                  {"mode": "AUTO", "arm": 1})])

        downlink: list[list] = []           # [[msg, t_queued, attempts]]
        arrivals: list[tuple] = []          # [(t_arrive, msg, pentry)]
        pending: list[dict] = []
        unconfirmed: list[dict] = []        # pending 中尚未确认者
        telemetry: list[dict] = []
        s_recv_times: list[float] = []      # s 类收报时刻（升序，供 bisect）
        reports: list[dict] = []
        timeline: list[dict] = []

        t = 0.0
        t_next_cmd = 0.0
        t_next_telem = 0.0
        wp_i = 0
        active: dict | None = None
        n_dropped_down = 0
        seq = 0

        while t < duration:
            avail, _rate = self.link_at(t)
            ap.set_link_status(avail)

            # ① 地面排程下发
            if t >= t_next_cmd:
                wp = self.mission[wp_i % len(self.mission)]
                wp_i += 1
                seq += 1
                downlink.append([make_waypoint(seq, t, *wp), t, 0])
                t_next_cmd += cfg.comm_period_s
                timeline.append({"t": t, "event": "cmd_queued"})

            # ② 下行传输（仅链路可用时）
            if downlink and avail:
                msg, tq, att = downlink[0]
                ok, mout, lat_ms = self.bit.transmit(msg)
                if ok:
                    if cfg.sem_downlink and mout is not None:
                        mout, _ = self.sem.corrupt([mout], cfg.sem_downlink[0])
                        mout = mout[0]
                    orig = (float(msg.fields["lat"]), float(msg.fields["lon"]))
                    entry = {"t_sent": tq, "sent": orig, "t_exec": None,
                             "exec": None, "t_confirm": None}
                    pending.append(entry)
                    unconfirmed.append(entry)
                    arrivals.append((t + lat_ms / 1e3, mout, entry))
                    downlink.pop(0)
                    timeline.append({"t": t, "event": "cmd_sent",
                                     "latency_ms": lat_ms})
                else:
                    downlink[0][2] = att + 1
                    if att + 1 >= cfg.max_downlink_attempts:
                        downlink.pop(0)
                        n_dropped_down += 1
                        timeline.append({"t": t, "event": "cmd_lost"})

            # ③ 到货 → 机载执行
            if arrivals:
                remain = []
                for (ta, mm, entry) in arrivals:
                    if ta <= t:
                        ap.apply([mm])
                        active = entry
                    else:
                        remain.append((ta, mm, entry))
                arrivals = remain

            # ④ 推进运动学
            self.bridge.step(dt)
            s = ap.state

            # ⑤ 到达判据（地面真值）
            if (active is not None and active["t_exec"] is None
                    and ap.mission_done):
                active["t_exec"] = t
                active["exec"] = (s["lat"], s["lon"])

            # ⑥ 上行遥测（W3.6：若挂载提炼器，则由 φ/ρ 提炼产生）
            if t >= t_next_telem:
                if self.extractor is not None:
                    msgs = self.extractor.extract_uplink(
                        self.phi_map,
                        MultiSourceState.from_autopilot(ap.state, t),
                        t, self._telem_seq)
                    self._telem_seq += 1
                else:
                    msgs = self.bridge.telemetry(t)
                for m in msgs:
                    if not avail:
                        continue
                    ok, mout, lat_ms = self.bit.transmit(m)
                    if not ok or mout is None:
                        continue
                    if cfg.sem_uplink and m.cls == "s":
                        mout, _ = self.sem.corrupt([mout], cfg.sem_uplink[0])
                        mout = mout[0]
                    tr = t + lat_ms / 1e3
                    telemetry.append({"t_sent": t, "t_recv": tr, "cls": m.cls})
                    if m.cls == "s":
                        s_recv_times.append(tr)
                        reports.append({
                            "t_recv": tr,
                            "compliance_ok": mout.compliance_ok(),
                            "fields_present": len(mout.numeric_items()),
                            "fields_required": _REPORT_FIELDS})
                t_next_telem += cfg.telem_period_s

            # ⑦ 地面确认：首个不早于 t_exec 的 s 类收报（bisect，O(log n)）
            if unconfirmed and s_recv_times:
                still = []
                for p in unconfirmed:
                    if p["t_exec"] is None:
                        still.append(p)
                        continue
                    j = bisect.bisect_left(s_recv_times, p["t_exec"])
                    if j < len(s_recv_times):
                        p["t_confirm"] = s_recv_times[j]
                    else:
                        still.append(p)
                unconfirmed = still

            t += dt

        return self._summarize(duration, pending, telemetry, reports,
                               timeline, n_dropped_down)

    # ---- 汇总 -----------------------------------------------------------
    def _summarize(self, duration, pending, telemetry, reports, timeline,
                   n_dropped_down) -> dict:
        commands = [{"t_sent": p["t_sent"], "t_confirm": p["t_confirm"],
                     "sent": list(p["sent"]),
                     "exec": list(p["exec"]) if p["exec"] else None}
                    for p in pending]
        recv_t = sorted(x["t_recv"] for x in telemetry if x["cls"] == "s")
        outages = []
        for a, b in zip(recv_t[:-1], recv_t[1:]):
            if b - a > self.cfg.outage_gap_s:
                outages.append({"t_start": a, "t_end": b, "gap_s": b - a})
        return {
            "duration_s": duration,
            "commands": commands,
            "telemetry": telemetry,
            "reports": reports,
            "timeline": timeline,
            "downlink_dropped": n_dropped_down,
            "outages": outages,
            "n_commands_sent": len(pending),
            "n_commands_confirmed": sum(
                1 for p in pending if p["t_confirm"] is not None),
        }
