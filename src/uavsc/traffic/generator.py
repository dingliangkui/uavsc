"""三类业务流量过程（W2.6，对应约束 C1/C2 与报告表 1 的业务画像）。

对应排期任务 2.6：指令 0.01–0.1 Hz 突发（重尾分布）；
监管报送 1 Hz 周期（法规硬约束）；任务语义 0.2–1 Hz 事件触发。

三类流量的性质（与报告表 1 画像一致）
-------------------------------------
========  ==============  ================  ================  ==========
类别       时间特征         长期平均          突发特征           保障等级
========  ==============  ================  ================  ==========
c 指令     突发簇发          0.0039 Hz（实测）   簇内峰值 95 Hz     **硬保障**
s 监管     严格周期           1.0 Hz（法规）      无突发             **硬保障(法规)**
t 任务语义 事件触发+心跳       0.5 Hz + 0.2 Hz   事件驱动          尽力而为
========  ==============  ================  ================  ==========

参数标定来源
------------
c 类的两个关键参数直接取自 W1 实测（全量 10 份日志 / 42310 s）：

* ``event_rate_hz = 0.0039`` —— 去重后 165 次事件 / 42310 s；
* ``cluster_peak_hz = 95.0`` —— 事件簇内瞬时并发峰值。

注意：报告表 1 写"指令 0.01–0.1 Hz"，那是**飞行时段内**的活动速率；
W1 实测的 0.0039 Hz 是**含大量静默时段的全程序均值**。
两者不矛盾——本模块同时保留"长期均值"与"簇内峰值"两个刻度，
正是为了不把突发特性平均掉（c 类的真实约束在峰值而非均值，
这一点在 W1 的 c 类码率重算中已确立）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: W1 实测锚点（全量 10 份日志）
W1_COMMAND_EVENT_RATE_HZ = 0.0039
W1_COMMAND_CLUSTER_PEAK_HZ = 95.0
#: GB 46750—2025 监管报送间隔上限（s）
GB46750_REPORT_PERIOD_S = 1.0


@dataclass(frozen=True)
class CommandTrafficConfig:
    """c 类指令流量参数。"""

    event_rate_hz: float = W1_COMMAND_EVENT_RATE_HZ
    cluster_frac: float = 0.70          # 事件中属于簇发的比例
    cluster_size_mean: float = 6.0      # 簇内平均事件数
    cluster_size_sigma: float = 0.8     # 簇大小的对数正态 sigma（重尾）
    intra_cluster_rate_hz: float = 30.0  # 簇内事件率（决定峰值量级）


@dataclass(frozen=True)
class ReportTrafficConfig:
    """s 类监管报送参数（法规硬约束）。"""

    period_s: float = GB46750_REPORT_PERIOD_S
    jitter_s: float = 0.0              # 法规要求严格周期，默认无抖动


@dataclass(frozen=True)
class TaskTrafficConfig:
    """t 类任务语义参数（事件触发 + 低频心跳）。"""

    event_rate_hz: float = 0.5
    heartbeat_period_s: float = 5.0     # 0.2 Hz 心跳


@dataclass(frozen=True)
class TrafficConfig:
    command: CommandTrafficConfig = field(default_factory=CommandTrafficConfig)
    report: ReportTrafficConfig = field(default_factory=ReportTrafficConfig)
    task: TaskTrafficConfig = field(default_factory=TaskTrafficConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrafficConfig":
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        t = doc.get("traffic", {})
        cmd = t.get("command", {})
        rep = t.get("report", {})
        tsk = t.get("task", {})
        return cls(
            command=CommandTrafficConfig(
                event_rate_hz=float(cmd.get("event_rate_hz",
                                            W1_COMMAND_EVENT_RATE_HZ)),
                cluster_frac=float(cmd.get("cluster_frac", 0.70)),
                cluster_size_mean=float(cmd.get("cluster_size_mean", 6.0)),
                cluster_size_sigma=float(cmd.get("cluster_size_sigma", 0.8)),
                intra_cluster_rate_hz=float(
                    cmd.get("intra_cluster_rate_hz", 30.0)),
            ),
            report=ReportTrafficConfig(
                period_s=float(rep.get("period_s", GB46750_REPORT_PERIOD_S)),
                jitter_s=float(rep.get("jitter_s", 0.0)),
            ),
            task=TaskTrafficConfig(
                event_rate_hz=float(tsk.get("event_rate_hz", 0.5)),
                heartbeat_period_s=float(tsk.get("heartbeat_period_s", 5.0)),
            ),
        )


def generate_command_events(duration_s: float, cfg: CommandTrafficConfig,
                            rng: np.random.Generator) -> np.ndarray:
    """生成 c 类指令事件时刻（秒，升序）。

    模型：**背景泊松 + 重尾突发簇**。

    * 背景事件（``1−cluster_frac``）按泊松均匀散布；
    * 簇发事件（``cluster_frac``）成簇到达：簇位置均匀，簇大小
      服从对数正态（重尾——小簇常见、大簇偶发），簇内事件按
      ``intra_cluster_rate_hz`` 的间隔密集排列。

    重尾簇是 c 类"均值很低但瞬时很高"的成因；若只建泊松过程，
    会把这一特性平均掉，W5 的突发处理就失去验证对象。
    """
    if duration_s <= 0:
        return np.zeros(0, dtype=np.float64)
    n_total = max(int(round(cfg.event_rate_hz * duration_s)), 0)
    if n_total == 0:
        return np.zeros(0, dtype=np.float64)

    # ① 背景部分
    n_bg = int(round(n_total * (1.0 - cfg.cluster_frac)))
    t_bg = rng.uniform(0.0, duration_s, n_bg) if n_bg else np.zeros(0)

    # ② 簇发部分
    n_cluster_events = n_total - n_bg
    events = []
    if n_cluster_events > 0 and cfg.cluster_size_mean > 0:
        n_clusters = max(int(round(n_cluster_events / cfg.cluster_size_mean)), 1)
        # 对数正态的期望为 exp(μ+σ²/2)，故须用 μ = ln(mean) − σ²/2 反解，
        # 使 E[簇大小] 恰等于 cluster_size_mean；否则事件总数会被系统性
        # 放大 exp(σ²/2) 倍（实测曾偏高约 38%）。
        sigma = cfg.cluster_size_sigma
        mu = math.log(cfg.cluster_size_mean) - 0.5 * sigma ** 2
        sizes = rng.lognormal(mu, sigma, n_clusters)
        sizes = np.maximum(np.round(sizes).astype(int), 1)
        starts = rng.uniform(0.0, duration_s, n_clusters)
        gap = 1.0 / max(cfg.intra_cluster_rate_hz, 1e-9)
        for s0, m in zip(starts, sizes):
            offsets = rng.exponential(gap, m)
            seq = s0 + np.cumsum(offsets)
            events.append(seq[(seq >= 0.0) & (seq <= duration_s)])
    t_cl = np.concatenate(events) if events else np.zeros(0)

    out = np.sort(np.concatenate([t_bg, t_cl]))
    return out


def generate_report_events(duration_s: float, cfg: ReportTrafficConfig,
                           rng: np.random.Generator) -> np.ndarray:
    """生成 s 类监管报送时刻：严格周期（可选抖动）。"""
    if duration_s <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.arange(cfg.period_s, duration_s + 1e-9, cfg.period_s)
    if cfg.jitter_s > 0:
        t = t + rng.normal(0.0, cfg.jitter_s, t.size)
        t = np.sort(t[(t >= 0.0) & (t <= duration_s)])
    return t


def generate_task_events(duration_s: float, cfg: TaskTrafficConfig,
                         rng: np.random.Generator) -> np.ndarray:
    """生成 t 类任务语义事件：泊松事件 + 周期心跳。"""
    if duration_s <= 0:
        return np.zeros(0, dtype=np.float64)
    n = max(int(round(cfg.event_rate_hz * duration_s)), 0)
    t_ev = rng.uniform(0.0, duration_s, n) if n else np.zeros(0)
    t_hb = (np.arange(cfg.heartbeat_period_s, duration_s + 1e-9,
                      cfg.heartbeat_period_s)
            if cfg.heartbeat_period_s > 0 else np.zeros(0))
    return np.sort(np.concatenate([t_ev, t_hb]))


def interval_stats(times: np.ndarray, duration_s: float) -> dict:
    """事件间隔分布与峰值速率统计。"""
    t = np.asarray(times, dtype=np.float64)
    if t.size < 2:
        return {"n": int(t.size), "rate_hz": (t.size / duration_s
                                              if duration_s else 0.0)}
    gaps = np.diff(t)
    # 瞬时峰值率：以 1 s 滑窗内的最大事件数
    win = 1.0
    edges = np.arange(0.0, duration_s + win, win)
    counts, _ = np.histogram(t, bins=edges)
    peak = float(counts.max()) / win if counts.size else 0.0
    return {
        "n": int(t.size),
        "rate_hz": float(t.size / duration_s) if duration_s else 0.0,
        "gap_mean_s": float(gaps.mean()),
        "gap_p50_s": float(np.percentile(gaps, 50)),
        "gap_p90_s": float(np.percentile(gaps, 90)),
        "gap_p99_s": float(np.percentile(gaps, 99)),
        "gap_min_s": float(gaps.min()),
        "peak_rate_hz_1s": peak,
    }


class TrafficGenerator:
    """三类业务流量的联合生成器（种子可复现）。"""

    def __init__(self, cfg: TrafficConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def generate(self, duration_s: float) -> dict:
        """生成三类事件序列。

        Returns
        -------
        dict
            ``{"c": times, "s": times, "t": times}``（秒，各自升序）
        """
        rng = self._rng
        return {
            "c": generate_command_events(duration_s, self.cfg.command, rng),
            "s": generate_report_events(duration_s, self.cfg.report, rng),
            "t": generate_task_events(duration_s, self.cfg.task, rng),
        }

    def statistics(self, duration_s: float) -> dict:
        """三类流量的统计画像。"""
        ev = self.generate(duration_s)
        return {k: interval_stats(v, duration_s) for k, v in ev.items()}

    def w1_consistency(self, duration_s: float) -> dict:
        """与 W1 实测锚点的一致性检验（验收项）。

        检查 c 类的长期事件率与簇内峰值是否落在实测锚点附近。
        """
        ev = self.generate(duration_s)
        st_c = interval_stats(ev["c"], duration_s)
        rate_err = (abs(st_c.get("rate_hz", 0.0) - W1_COMMAND_EVENT_RATE_HZ)
                    / W1_COMMAND_EVENT_RATE_HZ) if W1_COMMAND_EVENT_RATE_HZ else 0.0
        return {
            "c_rate_model_hz": st_c.get("rate_hz", 0.0),
            "c_rate_w1_hz": W1_COMMAND_EVENT_RATE_HZ,
            "c_rate_rel_err": rate_err,
            "c_peak_model_hz": st_c.get("peak_rate_hz_1s", 0.0),
            "c_peak_w1_hz": W1_COMMAND_CLUSTER_PEAK_HZ,
            "s_rate_hz": interval_stats(ev["s"], duration_s).get("rate_hz", 0.0),
            "s_period_ok": abs(
                interval_stats(ev["s"], duration_s).get("gap_mean_s", 0.0)
                - self.cfg.report.period_s) < 1e-6,
        }

    def profile_table(self, duration_s: float) -> list[dict]:
        """三类流量画像表（供报告与图表）。"""
        st = self.statistics(duration_s)
        names = {"c": "指令（硬保障）", "s": "监管报送（法规硬保障）",
                 "t": "任务语义（尽力而为）"}
        rows = []
        for k in ("c", "s", "t"):
            d = dict(st[k])
            d["biz_class"] = k
            d["name"] = names[k]
            rows.append(d)
        return rows
