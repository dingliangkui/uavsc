"""W5.5 中断 / 掉档三层响应机制（W7.8 修订：R7 违例口径修复）。

三层
----
========  =========================================================
业务       中断期处置
========  =========================================================
c 指令     北斗短报文兜底 **或** 中断期缓存，恢复后**按优先级补发**
s 监管报送  按语义切片**降采样**，恢复后**限时补报**
t 任务语义  **挂起**，恢复后按**价值排序**传输
========  =========================================================

星历预置
--------
切换时刻由星历**提前可预测**（W2 `HandoverProcess.predict_windows`），
在中断窗口前 `predict_lead_s` 秒完成关键语义（指令）**预发送**。

R7 修复说明（2026-10-12，W7.8）
-------------------------------
修订前 `violations` **恒为空列表**——注释写着"均不越界"，即把
"降采样 + 限时补报"直接当作达标，从未统计"s 报送间隔 > 1 s"。
W6 实测 `max_reg_gap_s = 7.0 s`（远超 1 s 限值）却记为"违例 0"：

* 监管报送是**周期性心跳**。中断期间跨过的报送时刻，其时间缺口
  **已经发生**；恢复后补报是**新的一次**报送，不能回溯消除该缺口。
* 因此 `n_violations` 现按**严格口径**统计（未在 due + 1 s 内发出即违例），
  同时并列给出宽松口径（补报期限内补齐即达标）。

容量模型
--------
**不能**用"时隙可用 / 不可用"的二元判定（1 s 时隙与 15 s 切换周期成整数倍，
会规律性命中每次切换，把 262 ms 的中断放大成整秒损失）。改用
:func:`uavsc.experiment.capacity.slot_capacity_bits` 按时隙内**可用时长积分**容量。

**预发送只对 c（事件型指令）生效，对 s（周期型报送）无效**——
这是本模块的核心物理判断：事件可以提前下发，心跳的时间戳无法预支。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from uavsc.channel.handover import HandoverConfig, HandoverProcess
from uavsc.experiment.capacity import slot_capacity_bits
from uavsc.experiment.compliance import compliance_two_calibers
from uavsc.shared.formulation import CLASSES, OptParams

__all__ = ["RecoveryConfig", "RecoveryLayer", "run_with_recovery"]


@dataclass
class RecoveryConfig:
    """三层响应与会话口径参数。"""

    predict_lead_s: float = 5.0            # 星历预发送提前量
    reg_backfill_deadline_s: float = 5.0   # s 类恢复后限时补报窗口（宽松口径）
    c_cmd_latency_max_s: float = 0.5       # C3：指令时延上限（报告口径）
    beidou_frame_bits: int = 560           # 北斗全球帧净荷
    beidou_admission_per_min: float = 1.0  # 北斗准入频次（帧/min）
    reg_interval_max_s: float = 1.0        # GB 46750：报送间隔上限（严格口径）
    reg_period_s: float = 1.0              # s 类报送周期
    slot_s: float = 1.0                    # 调度时隙

    @property
    def c_latency_judge_s(self) -> float:
        """C3 判据阈值。

        报告口径为 0.5 s，但在 1 s 调度时隙下不可能小于一个时隙；
        允许指令跨**两个**时隙（到达时隙 + 发送时隙），故取 ``2 × slot``。
        """
        return max(self.c_cmd_latency_max_s, 2.0 * self.slot_s)


@dataclass
class RecoveryLayer:
    """三层响应机制（动作级描述，供报告引用）。"""

    params: OptParams
    cfg: RecoveryConfig = field(default_factory=RecoveryConfig)

    def apply(self, t: float, available: bool, outage: bool,
              queues: dict[str, float]) -> dict:
        act = {}
        if not available or outage:
            act["c"] = "beidou_backup_or_buffer"
            act["s"] = "downsample"
            act["t"] = "suspend"
        else:
            act["c"] = "normal_or_backfill_by_priority"
            act["s"] = "normal_or_backfill_within_deadline"
            act["t"] = "normal_by_value"
        return act


def run_with_recovery(params: OptParams, link: dict,
                      handover_cfg: HandoverConfig,
                      traffic_path: Path | str | None = None,
                      cfg: RecoveryConfig | None = None, seed: int = 0
                      ) -> dict:
    """在冻结 L(t) 上运行三层响应，检验硬约束与预置有效性。

    三类业务到达（W1/W5 口径）：c 每 20 s 一条指令（47 B）；s 每 1 s 一次
    报送（``b_s2`` bit）；t 每 5 s 一次平台状态（8 B）。服务按 c > s > t
    的静态优先级，受时隙容量约束（见 :mod:`.capacity` 的积分模型）。

    Returns
    -------
    dict
        * ``n_violations`` / ``compliance_strict``（**严格口径**，R7 修复后）
        * ``n_violations_lenient`` / ``compliance_lenient``（宽松口径）
        * ``caliber_delta`` / ``max_reg_gap_s`` / ``max_c_delay_s``
        * ``presend_events`` / ``backfill_events`` / ``outage_slots`` 等
    """
    cfg = cfg or RecoveryConfig()
    slot = cfg.slot_s
    t_link = np.asarray(link["t_s"])
    n = int(np.floor(float(t_link[-1]) / slot))
    cap_slots = slot_capacity_bits(link, slot, params.eta)

    ho = HandoverProcess(handover_cfg, seed=seed)
    windows = ho.predict_windows(float(t_link[-1]))     # 星历预测窗口
    presend = ho.pre_send_deadlines(float(t_link[-1]))

    layer = RecoveryLayer(params, cfg)
    presend_events: list[dict] = []
    backfill_events: list[dict] = []
    no_capacity_slots = 0
    capacity_short_slots = 0
    beidou_quota = 0.0
    beidou_sent = 0

    c_bits = 47 * 8                                 # 376 bit
    t_bits = 8 * 8                                  # 64 bit
    s_bits = params.classes["s"].b_s2 * slot        # ≈259.7 bit

    q = {k: 0.0 for k in CLASSES}
    due_c: list[float] = []
    sent_c: list[float] = []
    sent_reg: list[float] = []
    deficit_s = 0.0
    served_s = 0.0            # s 连续流的累计已服务量（bit）
    t_delivered = 0
    t_arrived = 0

    for i in range(n):
        t = i * slot
        cap = float(cap_slots[i])
        a = cap > 1e-9
        if not a:
            no_capacity_slots += 1
        elif cap < s_bits:
            capacity_short_slots += 1

        beidou_quota = min(1.0, beidou_quota
                           + slot / 60.0 * cfg.beidou_admission_per_min)

        # ---- 到达 ----
        if i % 20 == 0:
            q["c"] += c_bits
            due_c.append(t)
        q["s"] += s_bits
        if i % 5 == 0:
            q["t"] += t_bits
            t_arrived += 1

        # ---- 星历预发送（仅对 c 生效）----
        if a and q["c"] > 1e-9:
            for (t_ho, t_dl, _dur) in presend:
                if 0.0 <= t_dl - t < slot:
                    q["c"] = 0.0
                    sent_c.append(t)
                    presend_events.append({"t": t, "handover_t": t_ho})
                    break

        # ---- 服务（静态优先级 c > s > t，受容量约束）----
        if a:
            # c：稍大的包，允许跨时隙拼接（376 bit 在最低档需 >1 个时隙）
            if q["c"] > 1e-9 and cap > 1e-9:
                x = min(q["c"], cap)
                q["c"] -= x
                cap -= x
                if q["c"] <= 1e-9:
                    sent_c.append(t)
            # s：**连续流**模型，按累计服务量折算报送完成。
            # 报送包（≈260 bit）在最低档仅需 0.65 s，可跨时隙拼接；
            # 若按"整包须在一个时隙内完成"处理，会把 262 ms 中断
            # 放大成整秒损失（实测严格达标率从 99.5% 跌到 71%）。
            if q["s"] > 1e-9 and cap > 1e-9:
                x = min(q["s"], cap)
                q["s"] -= x
                cap -= x
                served_s += x
                while served_s >= s_bits - 1e-6:
                    served_s -= s_bits
                    sent_reg.append(t)
            # t：尽力而为，容量不足即丢弃
            if q["t"] >= t_bits - 1e-6:
                if cap >= t_bits - 1e-6:
                    q["t"] -= t_bits
                    cap -= t_bits
                    t_delivered += 1
                else:
                    q["t"] = 0.0
            # 恢复后限时补报（宽松口径的唯一依据）
            if deficit_s > 0:
                backfill_events.append({"t": t, "bits": deficit_s})
                deficit_s = 0.0
        else:
            # 中断期：c 走北斗兜底（受帧长与准入频次双重约束）
            if (q["c"] > 1e-9 and q["c"] <= cfg.beidou_frame_bits
                    and beidou_quota >= 1.0):
                beidou_quota -= 1.0
                beidou_sent += 1
                q["c"] = 0.0
                sent_c.append(t)
            # s 降采样：丢弃积压，等待恢复后限时补报
            if q["s"] > 1e-9:
                deficit_s += q["s"]
                q["s"] = 0.0
            # t 挂起（保留队列，但中断期不增不服务）

        _ = layer.apply(t, a, not a, q)

    # ---- 合规判定（两口径）----
    due_reg = [i * slot for i in range(n)]
    comp = compliance_two_calibers(
        due_reg, sent_reg, period_s=cfg.reg_period_s,
        backfill_deadline_s=cfg.reg_backfill_deadline_s)

    # ---- c 指令时延 ----
    c_pairs = _match_pairs(due_c, sent_c)
    c_delays = [(s - d) if s is not None else float("inf") for d, s in c_pairs]
    max_c_delay = float(max(c_delays)) if c_delays else 0.0
    n_c_violations = sum(1 for x in c_delays
                         if x > cfg.c_latency_judge_s + 1e-9)

    # ---- 严格口径违例明细 ----
    violations: list[dict] = []
    for d, s in _match_pairs(due_reg, sent_reg):
        if s is None or s - d > cfg.reg_period_s + 0.05:
            violations.append({
                "type": "s_reg_interval_exceeded",
                "due_t": d, "sent_t": s,
                "gap_s": (s - d) if s is not None else float("inf"),
                "caliber": "strict"})
    for d, x in zip(due_c, c_delays):
        if x > cfg.c_latency_judge_s + 1e-9:
            violations.append({
                "type": "c_cmd_latency_exceeded",
                "due_t": d, "delay_s": x, "caliber": "strict"})

    return {
        "violations": violations,
        "n_violations": len(violations),
        "n_violations_strict": len(violations),
        "n_violations_lenient": int(comp.n_never),
        "compliance_strict": comp.rate_strict,
        "compliance_lenient": comp.rate_lenient,
        "caliber_delta": comp.caliber_delta,
        "compliance": comp.to_dict(),
        "presend_events": presend_events,
        "n_presend": len(presend_events),
        "backfill_events": backfill_events,
        "n_backfill": len(backfill_events),
        "outage_slots": no_capacity_slots,
        "capacity_short_slots": capacity_short_slots,
        "outage_frac": no_capacity_slots / max(n, 1),
        "max_c_delay_s": max_c_delay,
        "n_c_violations": n_c_violations,
        "max_reg_gap_s": comp.max_gap_s,
        "n_predicted_windows": len(windows),
        "beidou_frames_sent": beidou_sent,
        "n_slots": n,
        "n_reg_sent": len(sent_reg),
        "n_reg_due": len(due_reg),
        "n_c_due": len(due_c),
        "n_c_sent": len(sent_c),
        "t_delivered_frac": (t_delivered / t_arrived) if t_arrived else 1.0,
    }


def _match_pairs(due: list[float], sent: list[float]
                 ) -> list[tuple[float, float | None]]:
    """把 due 逐个匹配到最早的不早于它的 sent（一次发送只交割一次）。"""
    s = sorted(sent)
    out: list[tuple[float, float | None]] = []
    k = 0
    for d in due:
        while k < len(s) and s[k] < d - 0.05:
            k += 1
        if k < len(s):
            out.append((d, s[k]))
            k += 1
        else:
            out.append((d, None))
    return out
