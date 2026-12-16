"""W3.3 比特级失真注入器（三类）。

对应排期 3.3：① 信息丢帧（丢包率 0–30%）；② 量化误差（3–16 bit，
经纬高等监管关键量按"高 6 位"、速度/姿态等派生量按"低 3 位"的相对位宽）；
③ 时延（调度周期 + HARQ 重传 + 中断期缓存补发的联合时延，100–2000 ms）。

三类失真**可独立开关、独立扫描**。本模块只负责"单条消息通过链路后的样子"，
不负责中断缓存——那属于 W3.2 闭环的职责（链路 a(t)=0 时缓存、恢复后补发），
闭环再叠加本模块的时延，得到端到端时延。这样职责清晰、可分别标定。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from uavsc.shared.messages import NUMERIC_SPECS, QUANT_SPAN, SemanticMessage

#: 扫描范围（与排期 3.3 验收一致）
LOSS_RANGE = (0.0, 0.30)
QUANT_BITS_RANGE = (3, 16)
LATENCY_MS_RANGE = (100.0, 2000.0)

_M_PER_DEG_LAT = 111_320.0


@dataclass
class BitDistortionConfig:
    """比特级失真配置。"""

    loss_prob: float = 0.0               # 丢包率 ∈ [0, 0.30]
    quant_bits: int = 0                  # 0 = 关闭；否则 ∈ [3, 16]（'H' 字段位宽）
    latency_ms: float = 0.0              # 显式总时延；0 = 用解析式（调度+HARQ）
    sched_period_ms: float = 100.0       # 调度周期
    harq_rtt_ms: float = 200.0           # 单次 HARQ 往返
    max_retx: int = 3                    # 最大重传次数

    @property
    def enabled(self) -> bool:
        return (self.loss_prob > 0.0 or self.quant_bits > 0
                or self.latency_ms > 0.0)

    def effective_latency_ms(self) -> float:
        """传输时延（ms）：显式值优先，否则用 调度 + HARQ 解析式。"""
        return transport_latency_ms(self)

    def describe(self) -> str:
        return (f"loss={self.loss_prob:.2f}, quant={self.quant_bits}bit, "
                f"lat={self.effective_latency_ms():.0f}ms")


def expected_retx(loss_prob: float, max_retx: int) -> float:
    """截断几何分布下的期望重传次数 = Σ_{i=1..max} p^i。"""
    if loss_prob <= 0.0 or max_retx <= 0:
        return 0.0
    return float(sum(loss_prob ** i for i in range(1, max_retx + 1)))


def transport_latency_ms(cfg: BitDistortionConfig) -> float:
    """传输时延（ms）= 调度周期 + 期望 HARQ 重传 × RTT。

    显式 ``latency_ms`` > 0 时用作覆盖值（便于扫描 100–2000 ms 全区间）。
    """
    if cfg.latency_ms > 0.0:
        return cfg.latency_ms
    return cfg.sched_period_ms + expected_retx(
        cfg.loss_prob, cfg.max_retx) * cfg.harq_rtt_ms


# --------------------------------------------------------------------------
# 量化失真
# --------------------------------------------------------------------------
def field_bits(name: str, base_bits: int) -> int:
    """字段位宽：'H'（监管关键量）用 base_bits，'L'（派生量）用 base_bits−3。

    这样在 base_bits=6 时给出"经纬高 6 位 vs 低 3 位"，与排期口径一致。
    """
    if base_bits <= 0:
        return 0
    prio = NUMERIC_SPECS[name][2]
    return base_bits if prio == "H" else max(3, base_bits - 3)


def quantize_value(v: float, span: float, bits: int) -> float:
    """按**局域跨度** ``span`` 做定步长均匀量化。

    步长 = ``span / 2^bits``。用局域跨度而非全球量程（见
    :data:`uavsc.shared.messages.QUANT_SPAN`），否则低空作业区的量化失真
    会被夸张到数百公里、失去物理意义。``bits<=0`` 或 ``span<=0`` 原样返回。
    """
    if bits <= 0 or span <= 0:
        return float(v)
    step = span / float(2 ** bits)
    return float(round(float(v) / step) * step)


def quantize_message(msg: SemanticMessage, base_bits: int) -> SemanticMessage:
    """对消息的全部数值字段做定宽量化（不改变语义类型）。"""
    out = msg.copy()
    for k, v in msg.numeric_items().items():
        out.fields[k] = quantize_value(v, QUANT_SPAN[k],
                                       field_bits(k, base_bits))
    return out


def latlon_error_m(lat0: float, lon0: float, lat1: float,
                   lon1: float) -> float:
    """两点水平距离（m，小区域平面近似）。"""
    dn = (lat1 - lat0) * _M_PER_DEG_LAT
    de = (lon1 - lon0) * _M_PER_DEG_LAT * math.cos(math.radians(lat0))
    return math.hypot(dn, de)


# --------------------------------------------------------------------------
# 注入器
# --------------------------------------------------------------------------
class BitLevelDistorter:
    """三类比特级失真的联合注入器（种子可复现）。"""

    def __init__(self, cfg: BitDistortionConfig | None = None,
                 seed: int = 0) -> None:
        self.cfg = cfg or BitDistortionConfig()
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def transmit(self, msg: SemanticMessage
                 ) -> tuple[bool, SemanticMessage | None, float]:
        """一条消息过链路。

        Returns
        -------
        (delivered, msg_out, latency_ms)
            ``delivered=False`` 表示丢帧（msg_out 为 None）。
        """
        lat = transport_latency_ms(self.cfg)
        if self.cfg.loss_prob > 0.0 and self._rng.random() < self.cfg.loss_prob:
            return False, None, lat
        out = (quantize_message(msg, self.cfg.quant_bits)
               if self.cfg.quant_bits > 0 else msg.copy())
        return True, out, lat

    def waypoint_error_m(self, sent: SemanticMessage,
                        received: SemanticMessage) -> float:
        """量化引入的航点水平误差（m）。"""
        return latlon_error_m(float(sent.fields["lat"]),
                              float(sent.fields["lon"]),
                              float(received.fields["lat"]),
                              float(received.fields["lon"]))

    # ---- 单变量扫描 -----------------------------------------------------
    def scan_loss(self, probs: np.ndarray | None = None
                  ) -> list[dict]:
        """丢包率扫描（其余失真关闭）。"""
        probs = (np.linspace(LOSS_RANGE[0], LOSS_RANGE[1], 7)
                 if probs is None else np.asarray(probs))
        out = []
        for p in probs:
            out.append({"loss_prob": float(p),
                        "delivered_frac": float(1.0 - p),
                        "expected_retx": expected_retx(float(p),
                                                       self.cfg.max_retx)})
        return out

    def scan_quantization(self, bits: np.ndarray | None = None,
                          ref_waypoint: tuple[float, float] = (38.99, 116.0),
                          ) -> list[dict]:
        """量化位宽扫描：报告航点水平量化误差（m）。"""
        bits = (np.arange(QUANT_BITS_RANGE[0], QUANT_BITS_RANGE[1] + 1)
                if bits is None else np.asarray(bits))
        lat, lon = ref_waypoint
        sample = SemanticMessage("c", "WAYPOINT", 0.0, 0, 10,
                                 {"mode": "WAYPOINT", "lat": lat, "lon": lon,
                                  "alt_m": 120.0})
        out = []
        for b in bits:
            q = quantize_message(sample, int(b))
            step_deg = QUANT_SPAN["lat"] / 2 ** field_bits("lat", int(b))
            out.append({
                "quant_bits": int(b),
                "bits_high": field_bits("lat", int(b)),
                "bits_low": field_bits("v_n", int(b)),
                "waypoint_error_m": self.waypoint_error_m(sample, q),
                "lat_step_m": step_deg * _M_PER_DEG_LAT,
            })
        return out

    def scan_latency(self, lat_ms: np.ndarray | None = None) -> list[dict]:
        """时延扫描（HARQ 联合时延解析式）。"""
        lat_ms = (np.linspace(LATENCY_MS_RANGE[0], LATENCY_MS_RANGE[1], 8)
                  if lat_ms is None else np.asarray(lat_ms))
        return [{"latency_ms": float(x)} for x in lat_ms]
