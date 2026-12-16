"""周期切换中断注入（W2.2，对应约束 C4）。

对应排期任务 2.2：注入周期切换中断，默认周期 ≈15 s、单次中断
139–384 ms（文献 [25]）；中断窗口用星历提前预测；做成可配置随机过程。

物理含义（W2.1 已交叉验证）
--------------------------
"切换周期 15 s"并非任意取值：W2.1 的几何模型给出
**100 km 波束穿越时间 = 15.1 s**，与文献 [25] 的 15 s 吻合到 0.7%。
故本模块的每个切换事件 = **一次波束穿越导致的波束重配**，
中断时长即波束重配 + 链路重建的耗时。

可预测性（供 W5 预发送使用）
----------------------------
与随机丢包不同，**切换时刻由轨道几何完全确定**（星历可算）。
本模块同时提供：

* :meth:`HandoverProcess.outage_windows` —— 真值（含随机中断时长）
* :meth:`HandoverProcess.predict_windows` —— 星历预测值（时刻精确，
  时长按中位数保守估计），供 W5 在中断窗口前 ``predict_lead_s`` 秒
  完成关键语义预发送。

这正是约束 (C4)"中断窗口用星历提前预测"的可执行形式。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: 文献 [25] 的切换中断对照区间（ms）
LIT25_OUTAGE_MS = (139.0, 384.0)
#: 文献 [25] 的切换周期（s）
LIT25_PERIOD_S = 15.0


@dataclass(frozen=True)
class HandoverConfig:
    """切换中断参数。"""

    period_s: float = 15.0
    outage_ms_min: float = 139.0
    outage_ms_max: float = 384.0
    outage_dist: str = "uniform"        # uniform | lognormal
    predictable: bool = True
    predict_lead_s: float = 5.0
    phase_s: float = 0.0                # 首个切换时刻（星历相位）

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HandoverConfig":
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        h = doc["handover"]
        return cls(
            period_s=float(h["period_s"]),
            outage_ms_min=float(h["outage_ms_min"]),
            outage_ms_max=float(h["outage_ms_max"]),
            outage_dist=str(h.get("outage_dist", "uniform")),
            predictable=bool(h.get("predictable", True)),
            predict_lead_s=float(h.get("predict_lead_s", 5.0)),
        )

    @property
    def outage_mean_ms(self) -> float:
        return 0.5 * (self.outage_ms_min + self.outage_ms_max)

    @property
    def outage_duty_cycle(self) -> float:
        """停机时间比 = 平均中断时长 / 切换周期。"""
        return (self.outage_mean_ms * 1e-3) / self.period_s


class HandoverProcess:
    """周期切换中断的随机过程（种子可复现）。

    幂等性约定（重要）
    ------------------
    中断时长从一条**固定长度的随机数池**中按需截取（:meth:`_ensure_pool`），
    因此同一个实例上：

    * 多次调用 ``outage_windows(same_duration)`` 返回完全相同的序列；
    * 对不同的 ``duration``，较短窗口的结果是较长窗口的**前缀**。

    这保证 ``outage_mask`` / ``stats`` / ``predict_windows`` 看到的是
    同一条中断轨迹。若每次调用都重新抽随机数（早期实现的缺陷），
    这些接口会各自返回不同序列，掩码与统计就失去一致性。
    """

    #: 随机时长池的初始容量（足够覆盖典型实验时长）
    _POOL_SIZE = 8192

    def __init__(self, cfg: HandoverConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._durs_pool: np.ndarray | None = None

    def _ensure_pool(self, n: int) -> None:
        """确保随机时长池至少有 n 个样本（不足则扩容重抽）。"""
        if self._durs_pool is None:
            self._durs_pool = self._draw_durations(max(n, self._POOL_SIZE))
        elif self._durs_pool.size < n:
            self._durs_pool = self._draw_durations(
                max(n, self._durs_pool.size * 2))

    # ---- 切换时刻（确定性，星历可算）------------------------------------
    def handover_times(self, duration_s: float) -> np.ndarray:
        """区间 ``(0, duration_s]`` 内的切换时刻（秒）。"""
        if duration_s <= 0:
            return np.zeros(0, dtype=np.float64)
        n = int(np.floor((duration_s - self.cfg.phase_s) / self.cfg.period_s))
        n = max(n, 0)
        k = np.arange(1, n + 1, dtype=np.float64)
        return self.cfg.phase_s + k * self.cfg.period_s

    # ---- 中断时长（随机）------------------------------------------------
    def draw_durations(self, n: int) -> np.ndarray:
        """公开入口：抽取 n 个中断时长（ms），供非周期性切换事件复用。

        波束切换、随机掉链等事件与周期重配共用同一中断时长分布，
        在此暴露以避免各脚本各写一份分布逻辑（易漂移）。
        """
        return self._draw_durations(int(n))

    def _draw_durations(self, n: int) -> np.ndarray:
        """抽取 n 个中断时长（ms）。"""
        cfg = self.cfg
        if n <= 0:
            return np.zeros(0, dtype=np.float64)
        if cfg.outage_dist == "uniform":
            return self._rng.uniform(cfg.outage_ms_min, cfg.outage_ms_max, n)
        if cfg.outage_dist == "lognormal":
            # 以给定区间为 2σ 包络，反解 μ、σ，使中位数落在区间中点
            lo, hi = cfg.outage_ms_min, cfg.outage_ms_max
            mid = np.sqrt(lo * hi)
            sigma = np.log(hi / mid) / 2.0
            return np.clip(self._rng.lognormal(np.log(mid), sigma, n), lo, hi)
        # 未知分布 → 回退均匀
        return self._rng.uniform(cfg.outage_ms_min, cfg.outage_ms_max, n)

    # ---- 真值窗口 -------------------------------------------------------
    def outage_windows(self, duration_s: float) -> list[tuple[float, float]]:
        """中断窗口真值 ``[(t_start_s, dur_ms), ...]``（幂等）。"""
        times = self.handover_times(duration_s)
        if times.size == 0:
            return []
        self._ensure_pool(times.size)
        durs = self._durs_pool[:times.size]
        return [(float(t), float(d)) for t, d in zip(times, durs)]

    def predict_windows(self, duration_s: float
                        ) -> list[tuple[float, float]]:
        """星历预测的中断窗口：时刻精确，时长取中位数（保守）。

        与 :meth:`outage_windows` 的区别只在中断时长——预测时不知道
        真实随机时长，故按中位数估计。W5 的预发送据此提前
        ``predict_lead_s`` 秒完成关键语义投递。
        """
        times = self.handover_times(duration_s)
        mid = self.cfg.outage_mean_ms
        return [(float(t), float(mid)) for t in times]

    def pre_send_deadlines(self, duration_s: float
                           ) -> list[tuple[float, float, float]]:
        """预发送三元组 ``[(t_handover, t_deadline, dur_ms), ...]``。

        ``t_deadline = t_handover − predict_lead_s``，即须在此之前
        把关键语义（指令 + 监管报送）发送完毕。
        """
        return [(t, t - self.cfg.predict_lead_s, d)
                for t, d in self.predict_windows(duration_s)]

    # ---- 掩码 -----------------------------------------------------------
    def outage_mask(self, t_s: np.ndarray, duration_s: float | None = None
                    ) -> np.ndarray:
        """中断指示数组：``mask[i] = True`` 表示 t_s[i] 落在中断窗口内。"""
        t = np.asarray(t_s, dtype=np.float64)
        if duration_s is None:
            duration_s = float(t[-1]) if t.size else 0.0
        mask = np.zeros(t.size, dtype=bool)
        for t0, dur_ms in self.outage_windows(duration_s):
            mask |= (t >= t0) & (t < t0 + dur_ms * 1e-3)
        return mask

    # ---- 统计 -----------------------------------------------------------
    def stats(self, duration_s: float) -> dict:
        """中断过程统计，用于验收与报告。"""
        wins = self.outage_windows(duration_s)
        durs = np.array([d for _, d in wins], dtype=np.float64)
        if durs.size == 0:
            return {"n_handover": 0, "duration_s": duration_s}
        intervals = np.diff([t for t, _ in wins])
        total_outage_s = float(durs.sum() * 1e-3)
        return {
            "n_handover": int(durs.size),
            "duration_s": float(duration_s),
            "period_s": self.cfg.period_s,
            "outage_min_ms": float(durs.min()),
            "outage_max_ms": float(durs.max()),
            "outage_mean_ms": float(durs.mean()),
            "outage_std_ms": float(durs.std()),
            "outage_interval_mean_s": float(intervals.mean()) if intervals.size else float("nan"),
            "total_outage_s": total_outage_s,
            "duty_cycle": total_outage_s / duration_s if duration_s else 0.0,
            "within_spec": bool(durs.min() >= self.cfg.outage_ms_min - 1e-6
                                and durs.max() <= self.cfg.outage_ms_max + 1e-6),
        }

    def lit25_comparison(self, duration_s: float) -> dict:
        """与文献 [25] 的对照：周期与中断区间是否落在其报告范围内。"""
        st = self.stats(duration_s)
        lo, hi = LIT25_OUTAGE_MS
        return {
            "period_model_s": self.cfg.period_s,
            "period_lit_s": LIT25_PERIOD_S,
            "outage_model_ms": (st["outage_min_ms"], st["outage_max_ms"]),
            "outage_lit_ms": (lo, hi),
            "period_match": abs(self.cfg.period_s - LIT25_PERIOD_S) < 0.5,
            "outage_within_lit": bool(
                st["outage_min_ms"] >= lo - 1e-6
                and st["outage_max_ms"] <= hi + 1e-6),
        }
