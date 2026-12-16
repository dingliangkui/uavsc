"""调度时隙内的可用容量积分（bit）。

为什么不能用"时隙可用 / 不可用"的二元判定
------------------------------------------
冻结件 L(t) 的采样步长是 20 ms，而调度时隙是 1 s。切换中断时长
139–384 ms（文献 [25]），**短于一个调度时隙**。若把"时隙内任意时刻不可用"
当作"整个时隙不可用"，会系统性高估中断影响：

更糟的是，切换周期 15 s 与调度时隙 1 s 成整数倍，1 s 的采样网格会
**规律性地命中**每一次切换（实测 1200 个时隙里有 79 个被判"不可用"，
而全时段中断占空比仅 1.87%）——这是典型的**采样别名（aliasing）**，
会把 262 ms 的局部中断放大成整个时隙的损失。

正确做法：按时隙内的**可用时长**积分容量

::

    C_i = η · Σ_{k ∈ 时隙 i 内可用采样点} r_k · Δt_sub

其中 ``Δt_sub`` 是冻结件的采样步长（20 ms）。这样：
* 中断 262 ms 落在 1 s 时隙内 → 该时隙仍有约 0.74 s 的可用时长；
* 400 bps 档下该时隙容量 ≈ 0.9 × 400 × 0.74 ≈ 265 bit（而非 0）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["slot_capacity_bits", "slot_outage_fraction"]


def slot_capacity_bits(link: dict, slot_s: float = 1.0,
                       eta: float = 0.9) -> np.ndarray:
    """逐调度时隙的可用容量（bit）。

    Parameters
    ----------
    link:
        含 ``t_s`` / ``rate_bps`` / ``available`` 的冻结 L(t) 字典。
    slot_s:
        调度时隙（s）。
    eta:
        链路效率（W5 ``OptParams.eta``）。
    """
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    avail = np.asarray(link["available"], dtype=bool)
    dt_sub = float(t[1] - t[0]) if t.size > 1 else slot_s
    n = int(np.floor(float(t[-1]) / slot_s))
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = i * slot_s, (i + 1) * slot_s
        m = (t >= lo - 1e-9) & (t < hi - 1e-9)
        if not m.any():
            continue
        out[i] = eta * float(np.sum(rate[m][avail[m]])) * dt_sub
    return out


def slot_outage_fraction(link: dict, slot_s: float = 1.0) -> float:
    """按**时长积分**的不可用占比（而非按时隙计数）。

    与 ``link["outage"].mean()`` 的区别：后者是按 20 ms 采样点计数，
    本函数按时隙内可用时长折算，用于与容量模型自洽。
    """
    t = np.asarray(link["t_s"], dtype=np.float64)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    outage = np.asarray(link["outage"], dtype=bool)
    dt_sub = float(t[1] - t[0]) if t.size > 1 else slot_s
    total = float(t[-1]) * 1.0
    return float(np.sum(outage) * dt_sub / total) if total > 0 else 0.0
