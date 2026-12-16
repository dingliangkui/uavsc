"""双通道资源模型（W2.5，对应约束 C7）。

对应排期任务 2.5：卫星窄带 = 连续速率档位；北斗短报文 = 定长帧
（区域 14000 bit / 全球 560 bit）+ 准入频次上限 + 弱确认机制的离散资源。
二者并列构成混合整数结构，显式建模帧长硬约束与准入频次约束。

两条通道的性质对比
------------------
====================  ========================  ==========================
维度                   卫星窄带通道               北斗短报文通道
====================  ========================  ==========================
速率                   连续/分段常值 400–2400 bps   定长帧，帧内固定 14000/560 bit
时间粒度               帧级，可逐秒调度             帧级，但受准入频次硬约束
可用性                 随仰角/切换中断起伏           不受仰角影响（天通/北斗覆盖稳）
时延                   单跳 5–30 ms（含中断）        通常 1–5 s（长报文）或秒级短报文
确认机制               标准 ACK                     **弱确认**（不可靠回执）
定位                   主通道                       C2 兜底 + 应急报送
====================  ========================  ==========================

"560 bit 帧内语义表达完整"的判据
--------------------------------
这是 C7 的核心判据，形式化为：**在给定报送周期内，一帧的净荷位数
是否足以承载该周期内所需的语义码位数**：

::

    adequate(frame_bits, required_bps, period_s) ⇔ frame_bits ≥ required_bps · period_s

W1 实测给出 S2 提炼后的上链语义码率为 **584 bps**（含 s/t/c 三类），
而全球短报文帧长 560 bit —— 即 **1 帧 ≈ 0.96 秒的全部上链语义**。
这从信息量上支撑了"短报文可作兜底通道"的设计，
但**准入频次**（典型 ≤1 帧/min）决定了它无法替代 1 Hz 的监管报送主通道。

混合整数结构
------------
::

    连续部分：r(t) ∈ {400, 600, 1200, 2400}          （卫星通道速率，W5 决策变量）
    整数部分：n_B(t) ∈ ℤ⁺, 0 ≤ n_B(t) ≤ f_max·Δt    （短报文帧数，准入频次约束）

两者并列使 W5 的分配问题成为**混合整数规划**：连续松弛只对 r(t) 有效，
n_B(t) 必须保持整数——这正是 W5.1「松弛策略」要显式论证的一点。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BeidouConfig:
    """北斗短报文通道参数。"""

    frame_bits_region: int = 14000
    frame_bits_global: int = 560
    max_frames_per_min: float = 1.0     # 准入频次上限（保守）
    weak_ack: bool = True               # 弱确认（不可靠回执）
    ack_success_prob: float = 0.85      # 弱确认下的回执成功率（量级估算）

    @classmethod
    def from_yaml(cls, const_path: str | Path,
                  overhead_path: str | Path | None = None) -> "BeidouConfig":
        """加载北斗通道参数。

        分工（保持单一数据源）：
          * **帧长**（14000 / 560 bit）取自 ``params/overhead.yaml``
            —— 该文件是带宽账本与帧长规格的唯一权威来源；
          * **运行参数**（准入频次、弱确认）取自 ``params/constellation.yaml``
            的 ``beidou`` 段（不存在时用默认值）。
        """
        import yaml

        const_path = Path(const_path)
        if overhead_path is None:
            overhead_path = const_path.parent / "overhead.yaml"
        ov = yaml.safe_load(Path(overhead_path).read_text(encoding="utf-8"))
        frame_region = int(ov["beidou_frame_bits_region"])
        frame_global = int(ov["beidou_frame_bits_global"])

        b = (yaml.safe_load(const_path.read_text(encoding="utf-8"))
             .get("beidou", {}) or {})
        return cls(
            frame_bits_region=frame_region,
            frame_bits_global=frame_global,
            max_frames_per_min=float(b.get("max_frames_per_min", 1.0)),
            weak_ack=bool(b.get("weak_ack", True)),
            ack_success_prob=float(b.get("ack_success_prob", 0.85)),
        )

    def frame_bits(self, region: bool = True) -> int:
        return self.frame_bits_region if region else self.frame_bits_global


@dataclass(frozen=True)
class SatelliteConfig:
    """卫星窄带通道参数。"""

    tiers_bps: tuple[int, ...] = (400, 600, 1200, 2400)
    continuous: bool = True     # 档位间可调度（混合整数中的连续部分）

    @classmethod
    def from_yaml(cls, overhead_path: str | Path) -> "SatelliteConfig":
        """档位取自 ``params/overhead.yaml`` 的 ``rate_tiers``（单一数据源）。"""
        import yaml

        doc = yaml.safe_load(Path(overhead_path).read_text(encoding="utf-8"))
        return cls(tiers_bps=tuple(int(x) for x in doc["rate_tiers"]))


# ---------------------------------------------------------------------------
# 帧长充分性判据（C7 核心）
# ---------------------------------------------------------------------------
def frame_adequate(frame_bits: int, required_bps: float,
                   period_s: float = 1.0) -> bool:
    """一帧能否在 ``period_s`` 内承载 ``required_bps`` 的语义量。"""
    return frame_bits >= required_bps * period_s


def frame_adequacy(required_bps: float, cfg: BeidouConfig,
                   period_s: float = 1.0) -> dict:
    """对区域/全球两种帧长同时给出充分性判定与裕量。"""
    need = required_bps * period_s
    out = {"required_bps": required_bps, "period_s": period_s,
           "required_bits": need}
    for name, bits in (("region", cfg.frame_bits_region),
                       ("global", cfg.frame_bits_global)):
        frames_per_period = need / bits
        out[name] = {
            "frame_bits": bits,
            "adequate": bits >= need,
            "margin_bits": bits - need,
            "frames_to_carry_period": frames_per_period,
            "periods_per_frame": (bits / required_bps) if required_bps > 0
            else float("inf"),
        }
    return out


def beidou_admission_capacity(cfg: BeidouConfig,
                              window_s: float = 60.0) -> dict:
    """准入频次约束下，窗口内可发送的帧数与可承载的净荷量。"""
    n = cfg.max_frames_per_min * (window_s / 60.0)
    return {
        "window_s": window_s,
        "n_frames": n,
        "bits_region": n * cfg.frame_bits_region,
        "bits_global": n * cfg.frame_bits_global,
        "max_rate_region_bps": n * cfg.frame_bits_region / window_s,
        "max_rate_global_bps": n * cfg.frame_bits_global / window_s,
    }


def can_replace_main_channel(cfg: BeidouConfig,
                             report_period_s: float = 1.0) -> dict:
    """短报文能否替代 1 Hz 监管报送主通道？

    判据：准入频次须能支撑 ``1/report_period_s`` 帧/秒的频率。
    """
    required_per_s = 1.0 / report_period_s
    required_per_min = required_per_s * 60.0
    ok = cfg.max_frames_per_min >= required_per_min
    return {
        "report_period_s": report_period_s,
        "required_frames_per_min": required_per_min,
        "admitted_frames_per_min": cfg.max_frames_per_min,
        "can_replace_main": bool(ok),
        "gap_factor": (required_per_min / cfg.max_frames_per_min
                       if cfg.max_frames_per_min > 0 else float("inf")),
    }


# ---------------------------------------------------------------------------
# 双通道联合模型
# ---------------------------------------------------------------------------
class DualChannelModel:
    """卫星窄带 + 北斗短报文的并列资源模型。"""

    def __init__(self, sat: SatelliteConfig, beidou: BeidouConfig) -> None:
        self.sat = sat
        self.beidou = beidou

    # ---- 容量 -----------------------------------------------------------
    def satellite_bits(self, r_bps: float, window_s: float) -> float:
        """卫星通道在窗口内的净荷位数。"""
        return max(r_bps, 0.0) * window_s

    def beidou_bits(self, n_frames: int, region: bool = True) -> int:
        """短报文通道的净荷位数（整数帧）。"""
        return int(max(n_frames, 0)) * self.beidou.frame_bits(region)

    def beidou_max_frames(self, window_s: float) -> int:
        """窗口内的最大可发射帧数（向下取整，体现整数约束）。"""
        raw = self.beidou.max_frames_per_min * (window_s / 60.0)
        return int(math.floor(raw + 1e-9))

    # ---- 混合整数结构说明 -----------------------------------------------
    def mip_structure(self) -> dict:
        """输出 W5.1 形式化所需的变量类型划分。"""
        return {
            "continuous_vars": {
                "r(t)": f"卫星通道速率，取值 {self.sat.tiers_bps} bps"
                        "（分段常值，可连续松弛到区间 [400,2400]）",
                "rho_k(t)": "各业务语义压缩率，连续 ∈ [0,1]（研究内容二）",
            },
            "integer_vars": {
                "n_B(t)": "短报文帧数，非负整数；"
                          f"约束 n_B(t) ≤ {self.beidou.max_frames_per_min}·Δt/60",
                "x_i(t)": "通道指派 0/1 变量（W5.2 分层求解的第一层）",
            },
            "hard_constraints": [
                f"短报文帧长 ≤ {self.beidou.frame_bits_region} bit（区域）"
                f" / {self.beidou.frame_bits_global} bit（全球）",
                f"准入频次 ≤ {self.beidou.max_frames_per_min} 帧/min",
                "帧内净荷不可跨帧切割（定长帧的原子性）",
            ],
            "relaxation_note": (
                "r(t) 可连续松弛；n_B(t) 与 x_i(t) 必须保持整数/二值——"
                "这是分层求解（W5.2）的必要性来源之一。"
            ),
        }

    def summary(self, window_s: float = 60.0,
                required_bps: float | None = None) -> dict:
        """双通道资源汇总，供报告与 M1 验收引用。"""
        adm = beidou_admission_capacity(self.beidou, window_s)
        out = {
            "satellite_tiers_bps": list(self.sat.tiers_bps),
            "satellite_max_bps": max(self.sat.tiers_bps),
            "beidou_frame_region_bits": self.beidou.frame_bits_region,
            "beidou_frame_global_bits": self.beidou.frame_bits_global,
            "beidou_admission": adm,
            "beidou_replace_main": can_replace_main_channel(self.beidou),
        }
        if required_bps is not None:
            out["frame_adequacy"] = frame_adequacy(required_bps, self.beidou)
        return out
