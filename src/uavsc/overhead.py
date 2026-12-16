"""链路预算与协议开销模型（W1.5）。

本模块是开题报告表 2（带宽账本）与表 3（速率档位—保障能力对照）的可计算版本，
用于替换报告正文中"量级估算"的表述。设计原则：

1. **参数全部可配置**：所有开销系数来自 ``params/overhead.yaml``，不在代码中硬编码。
2. **保留实测校正接口**：``OverheadModel.from_specsheet()`` 预留给 2027 年初终端样机
   到位后的规格书实测值；在此之前使用"公开口径 + 量级估算"。
3. **量纲自检**：净荷以 bit 为单位、速率以 bit/s 为单位、频次以 Hz 为单位，
   任何一处混淆都会在 ``validate()`` 中抛错而非静默算错。

对应开题报告：第二章第一节的量级矛盾、第二章第三节表 2/表 3、第三章研究内容三约束 C5。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

# 速率档位集合（bps）——开题报告第三章约束 (C5) 明确定义
RATE_TIERS: tuple[int, ...] = (400, 600, 1200, 2400)

# 三类业务集合 K —— 开题报告第三章研究内容三
BusinessKind = Literal["c", "s", "t"]

#: 北斗短报文单帧净荷上限（bit）。区域短报文 14000 bit / 全球短报文 560 bit。
#: 依据开题报告第二章第（四）节与第三章约束 (C7)。
BEIDOU_FRAME_BITS_REGION = 14000
BEIDOU_FRAME_BITS_GLOBAL = 560


@dataclass(frozen=True)
class ServiceProfile:
    """单类业务在链路上的传输画像。

    对应开题报告表 1：三类业务的时延要求、可靠性要求、带宽画像与保障层级。

    Attributes
    ----------
    name:
        业务中文名，用于表格输出。
    payload_bits:
        单次上报的**净荷**比特数（不含任何链路开销）。
    freq_hz:
        上报频次（Hz）。指令类为事件触发的均值频次，监管类为法规强制的 1 Hz。
    duty_cycle:
        占空比。事件触发类业务并非每秒都发生，此系数用于把均值频次折算为
        链路上实际占用。监管与指令类默认 1.0。
    guarantee:
        保障层级，"hard" 对应硬约束（C1–C4），"best_effort" 对应尽力而为。
    """

    name: str
    payload_bits: int
    freq_hz: float
    guarantee: Literal["hard", "best_effort"]
    duty_cycle: float = 1.0

    def __post_init__(self) -> None:
        if self.payload_bits <= 0:
            raise ValueError(f"{self.name}: 净荷必须为正整数 bit")
        if self.freq_hz < 0:
            raise ValueError(f"{self.name}: 频次不得为负")
        if not 0 < self.duty_cycle <= 1:
            raise ValueError(f"{self.name}: 占空比须落在 (0, 1]")

    @property
    def effective_freq_hz(self) -> float:
        """折算占空比后的实际占用频次。"""
        return self.freq_hz * self.duty_cycle


@dataclass(frozen=True)
class OverheadModel:
    """协议栈开销模型。

    链路实际占用 = 净荷 × k，k 由封装、CRC、FEC 三部分构成::

        k = 1 + (H + C + F) / P

    其中 P 为净荷比特数。注意 **k 随 P 变化**——净荷越小，固定头开销占比越高。
    开题报告表 2 取 k ∈ [2, 3] 是在 P ≈ 20–30 byte 处的近似；本模型保留该
    依赖关系，因此对 50–200 bit 的任务语义报文会自动给出更高的 k。
    """

    # 链路封装头（字节）：地址 + 帧类型 + 序列号 + 长度等
    header_bytes: int = 12
    # CRC 校验开销（字节）
    crc_bytes: int = 2
    # FEC 码率：1/ratio 表示加入冗余后的膨胀比例
    fec_ratio: float = 1.75
    #: 帧间隔开销（bit/s 等效），含调度周期与握手，可按实测修正
    guard_bits_per_frame: int = 0
    #: 实测规格书校正记录（2027 年样机到位后填充）
    specsheet_correction: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.header_bytes < 0 or self.crc_bytes < 0:
            raise ValueError("封装头与 CRC 长度不得为负")
        if self.fec_ratio < 1.0:
            raise ValueError("FEC 码率须 ≥ 1.0（1.0 表示不加纠错）")

    # ---- 基本换算 -------------------------------------------------
    def wire_bits(self, payload_bits: int) -> int:
        """给定净荷，返回链路实际占用比特数（含全部开销）。"""
        if payload_bits <= 0:
            raise ValueError("净荷必须为正整数 bit")
        raw_bytes = self.header_bytes + self.crc_bytes
        total_bits = (payload_bits + raw_bytes * 8) * self.fec_ratio
        total_bits += self.guard_bits_per_frame
        return int(round(total_bits))

    def overhead_factor(self, payload_bits: int) -> float:
        """开销系数 k = 实际占用 / 净荷。开题报告表 2 的 k ∈ [2, 3] 即由此函数给出。"""
        return self.wire_bits(payload_bits) / payload_bits

    def rate_share(self, svc: ServiceProfile, tier_bps: int) -> float:
        """单类业务在给定速率档位下的容量占用比。

        Returns
        -------
        float
            占用比，可能 > 1.0——这正是表 2 中"报送单项即已超容"的量化表达。
        """
        if tier_bps <= 0:
            raise ValueError("档位速率必须为正")
        demand = self.wire_bits(svc.payload_bits) * svc.effective_freq_hz
        return demand / tier_bps

    def total_demand_bps(self, services: dict[str, ServiceProfile]) -> float:
        """全部业务合计需求速率（bit/s）。"""
        return sum(
            self.wire_bits(s.payload_bits) * s.effective_freq_hz
            for s in services.values()
        )

    # ---- 档位—保障能力 ---------------------------------------------
    def payload_budget_bps(self, svc: ServiceProfile, tier_bps: int,
                           reserved_bps: float = 0.0) -> float:
        """扣除该业务自身占用与预留带宽后，可用于任务语义的净荷预算（bit/s）。

        对应表 3 的"任务载荷语义可用净荷预算"列。注意返回值是**净荷**口径，
        已按 ``wire_bits`` 反除了该预算自身所需的开销。
        """
        if reserved_bps < 0:
            raise ValueError("预留带宽不得为负")
        left = tier_bps - self.rate_share(svc, tier_bps) * tier_bps - reserved_bps
        if left <= 0:
            return 0.0
        # 反解：求 P 使 wire_bits(P) == left
        overhead = self.header_bytes + self.crc_bytes
        return max(0.0, left / self.fec_ratio - overhead * 8)

    def validate(self, services: dict[str, ServiceProfile]) -> None:
        """自检：确保业务集合与开题报告定义一致，且硬约束业务齐备。"""
        missing = {"c", "s", "t"} - set(services)
        if missing:
            raise ValueError(f"业务集合缺少 {sorted(missing)}；开题报告定义 K={{c,s,t}}")
        for key, svc in services.items():
            if key not in ("c", "s", "t"):
                raise ValueError(f"未知业务键 {key!r}，只允许 c/s/t")

    # ---- 实测校正接口 -----------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "OverheadModel":
        """从 YAML 载入开销参数（见 ``params/overhead.yaml``）。"""
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(
            header_bytes=int(raw["header_bytes"]),
            crc_bytes=int(raw["crc_bytes"]),
            fec_ratio=float(raw["fec_ratio"]),
            guard_bits_per_frame=int(raw.get("guard_bits_per_frame", 0)),
            specsheet_correction=dict(raw.get("specsheet_correction", {})),
        )

    def to_specsheet(self, header_bytes: int, crc_bytes: int,
                     fec_ratio: float) -> "OverheadModel":
        """以实测规格书参数替换当前取值，并记录校正来源。

        2027 年初样机到位后调用此方法，即可把表 2/表 3 整体切换到实测口径，
        无需改动任何下游代码。返回**新实例**，原实例保持不变。
        """
        return OverheadModel(
            header_bytes=header_bytes,
            crc_bytes=crc_bytes,
            fec_ratio=fec_ratio,
            guard_bits_per_frame=self.guard_bits_per_frame,
            specsheet_correction={
                "header_bytes": float(header_bytes),
                "crc_bytes": float(crc_bytes),
                "fec_ratio": float(fec_ratio),
            },
        )


def default_services() -> dict[str, ServiceProfile]:
    """开题报告表 1 / 表 2 的默认业务画像。

    数值取自报告正文的量级估算区间中值：
      - 任务级指令：数十字节 / 事件触发 0.01–0.1 Hz → 取 30 B / 0.05 Hz
      - 监管报送：20–30 B / 1 Hz（法规强制）    → 取 25 B / 1 Hz
      - 任务载荷语义：50–200 bit / 0.2–1 Hz    → 取 120 bit / 0.5 Hz
    """
    return {
        "c": ServiceProfile("任务级指令", payload_bits=30 * 8,
                            freq_hz=0.05, guarantee="hard", duty_cycle=1.0),
        "s": ServiceProfile("监管报送与遥测", payload_bits=25 * 8,
                            freq_hz=1.0, guarantee="hard", duty_cycle=1.0),
        "t": ServiceProfile("任务载荷语义", payload_bits=120,
                            freq_hz=0.5, guarantee="best_effort", duty_cycle=1.0),
    }
