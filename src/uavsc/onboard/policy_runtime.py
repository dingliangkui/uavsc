"""W5.6 查表运行时（在线，轻量插值）。

运行时开销目标：查表 + 一维插值 ≪ 在线求解。相对 W5.3 的单步 SLSQP
（毫秒级），本运行时应为**微秒级**。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from uavsc.ground.library import (ConfigLibrary, queue_level_of)

__all__ = ["RuntimePolicy"]


@dataclass
class RuntimePolicy:
    """查表运行时：按 (r,a,queue,tops) 取预置 φ，队列维做线性插值。"""

    library: ConfigLibrary

    def act(self, r_bps: float, available: bool,
            queue_bits: dict[str, float], tops: float) -> dict:
        total_q = float(sum(queue_bits.values()))
        qref = self.library.queue_ref_bits
        # 队列维线性插值（在相邻两档之间）
        frac = min(1.0, max(0.0, total_q / max(qref, 1e-9))) * \
            (4 - 1)      # Q_LEVELS-1
        lo = int(np.floor(frac))
        hi = min(3, lo + 1)
        w = frac - lo
        r = min((400.0, 600.0, 1200.0, 2400.0), key=lambda x: abs(x - r_bps))
        t = min((1.0, 1.5, 2.0), key=lambda x: abs(x - tops))
        a = bool(available)
        p_lo = self.library.table[(r, a, lo, t)]["phi"]
        p_hi = self.library.table[(r, a, hi, t)]["phi"]
        phi = {k: (1 - w) * p_lo[k] + w * p_hi[k] for k in p_lo}
        return {"phi": phi, "q_level_lo": lo, "q_level_hi": hi, "w": w}

    def benchmark(self, n: int = 20000, seed: int = 0) -> dict:
        """实测查表耗时。"""
        rng = np.random.default_rng(seed)
        rs = rng.choice([400.0, 600.0, 1200.0, 2400.0], n)
        to = rng.choice([1.0, 1.5, 2.0], n)
        qs = rng.uniform(0, 4000, (n, 3))
        av = rng.integers(0, 2, n).astype(bool)
        ts = []
        for i in range(n):
            t0 = time.perf_counter()
            self.act(float(rs[i]), bool(av[i]),
                     {"c": qs[i, 0], "s": qs[i, 1], "t": qs[i, 2]},
                     float(to[i]))
            ts.append((time.perf_counter() - t0) * 1e6)
        ts = np.array(ts)
        return {"n": n, "us_mean": float(ts.mean()),
                "us_p99": float(np.percentile(ts, 99)),
                "us_max": float(ts.max())}
