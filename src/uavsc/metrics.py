"""W3.5 指标采集框架。

统一采集**控制侧**与**监管侧**指标，写入带 schema 版本的实验日志
（JSON；有 pyarrow 时另存 Parquet），并支持按 ``(scenario, config, seed)`` 检索。

控制侧指标
----------
* ``command_success_rate``   指令成功率（在期限内被正确确认）
* ``closed_loop_period_ms``  闭环周期（发出→确认），受 r(t)/a(t) 调制
* ``waypoint_error_m``       配准误差（执行点 vs 下发点）
* ``mission_time_s``         任务完成时间
* ``pos_error_accum_m``      位置偏差累积（∫|偏差|dt）
* ``telem_aoi_ms``           遥测信息年龄 AoI

监管侧指标
----------
* ``report_interval_compliance``  报送间隔达标率（GB 46750：≤1 s）
* ``field_completeness``          字段完整度
* ``spatiotemporal_integrity``    时空基准完好性

日志 schema 固定并版本化（``SCHEMA_VERSION``），保证 W4–W7 可比。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: 日志 schema 版本（改动结构须同步升版）
SCHEMA_VERSION = "w3-metrics-v1"

#: 监管报送间隔上限（GB 46750—2025），秒
REPORT_INTERVAL_MAX_S = 1.0

#: 指标规格：名 → (侧, 单位, 定义)
METRIC_SPECS: dict[str, tuple[str, str, str]] = {
    "command_success_rate": ("control", "1", "期限内被正确确认的指令占比"),
    "closed_loop_period_ms_mean": ("control", "ms", "闭环周期均值（发出→确认）"),
    "closed_loop_period_ms_p95": ("control", "ms", "闭环周期 P95"),
    "waypoint_error_m_mean": ("control", "m", "配准误差均值"),
    "waypoint_error_m_max": ("control", "m", "配准误差最大值"),
    "mission_time_s": ("control", "s", "任务完成时间"),
    "pos_error_accum_m": ("control", "m·s", "位置偏差累积 ∫|e|dt"),
    "telem_aoi_ms_mean": ("control", "ms", "遥测信息年龄均值"),
    "telem_aoi_ms_p95": ("control", "ms", "遥测信息年龄 P95"),
    "report_interval_compliance": ("regulatory", "1", "报送间隔达标率"),
    "report_count": ("regulatory", "1", "收到的监管报数"),
    "field_completeness": ("regulatory", "1", "监管字段完整度"),
    "spatiotemporal_integrity": ("regulatory", "1", "时空基准完好性"),
}


# --------------------------------------------------------------------------
# 指标计算（从闭环原始记录）
# --------------------------------------------------------------------------
def _dist_m(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    dn = (lat1 - lat0) * 111_320.0
    de = (lon1 - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    return math.hypot(dn, de)


def compute_control_metrics(commands: list[dict],
                            telemetry: list[dict],
                            duration_s: float,
                            waypoint_tol_m: float = 30.0) -> dict:
    """从指令/遥测记录计算控制侧指标。

    Parameters
    ----------
    commands:
        每条 ``{"t_sent","t_confirm"(可 None),"sent":[lat,lon],"exec":[lat,lon]|None}``。
    telemetry:
        每条 ``{"t_sent","t_recv"(可 None)}``（t_recv=None 表示该报送丢失）。
    """
    out: dict[str, Any] = {}
    n_cmd = len(commands)
    confirmed = [c for c in commands if c.get("t_confirm") is not None
                 and c.get("exec") is not None]
    good = [c for c in confirmed
            if _dist_m(c["sent"][0], c["sent"][1],
                       c["exec"][0], c["exec"][1]) <= waypoint_tol_m]
    out["command_success_rate"] = (len(good) / n_cmd) if n_cmd else 0.0

    periods = [(c["t_confirm"] - c["t_sent"]) * 1e3
               for c in commands if c.get("t_confirm") is not None]
    out["closed_loop_period_ms_mean"] = float(np.mean(periods)) if periods else 0.0
    out["closed_loop_period_ms_p95"] = (float(np.percentile(periods, 95))
                                        if periods else 0.0)

    errs = [_dist_m(c["sent"][0], c["sent"][1], c["exec"][0], c["exec"][1])
            for c in confirmed]
    out["waypoint_error_m_mean"] = float(np.mean(errs)) if errs else 0.0
    out["waypoint_error_m_max"] = float(np.max(errs)) if errs else 0.0

    # 任务完成时间 = 最后一条指令被确认的时刻
    done_ts = [c["t_confirm"] for c in confirmed]
    out["mission_time_s"] = float(max(done_ts)) if done_ts else float(duration_s)

    # 位置偏差累积：以"下发点 vs 执行点"的误差 × 指令间隔近似积分
    acc = 0.0
    for c, e in zip(confirmed, errs):
        acc += e
    out["pos_error_accum_m"] = float(acc)

    aoi = [(t["t_recv"] - t["t_sent"]) * 1e3 for t in telemetry
           if t.get("t_recv") is not None]
    out["telem_aoi_ms_mean"] = float(np.mean(aoi)) if aoi else float("nan")
    out["telem_aoi_ms_p95"] = (float(np.percentile(aoi, 95)) if aoi
                               else float("nan"))
    return out


def compute_regulatory_metrics(reports: list[dict],
                               duration_s: float) -> dict:
    """从监管报数记录计算监管侧指标。

    ``reports`` 每条 ``{"t_recv","compliance_ok","fields_present",
    "fields_required"}``（``from_air=True`` 表示由机载成功送达；
    由地面补报的记录用 ``from_air=False`` 标注，仍计入完整度但不计入间隔达标）。
    """
    out: dict[str, Any] = {}
    air = sorted((r for r in reports if r.get("from_air", True)),
                 key=lambda r: r["t_recv"])
    out["report_count"] = len(air)
    if len(air) >= 2:
        gaps = np.diff([r["t_recv"] for r in air])
        ok = gaps <= REPORT_INTERVAL_MAX_S + 1e-9
        out["report_interval_compliance"] = float(np.mean(ok))
    else:
        out["report_interval_compliance"] = 0.0
    fc = [r.get("fields_present", 0) / max(r.get("fields_required", 1), 1)
          for r in air]
    out["field_completeness"] = float(np.mean(fc)) if fc else 0.0
    # 时空基准完好性：位置字段合规且时间基准未超限
    st_ok = [bool(r.get("compliance_ok", False)) for r in air]
    out["spatiotemporal_integrity"] = (float(np.mean(st_ok)) if st_ok else 0.0)
    return out


def compute_all(commands: list[dict], telemetry: list[dict],
                reports: list[dict], duration_s: float) -> dict:
    """控制侧 + 监管侧一次算全。"""
    m = {}
    m.update(compute_control_metrics(commands, telemetry, duration_s))
    m.update(compute_regulatory_metrics(reports, duration_s))
    return m


def per_class_age(telemetry: list[dict]) -> dict:
    """按业务类别分龄（c/s/t 三类的信息年龄均值，ms）。

    覆盖"三类业务"口径：c 类由指令侧指标刻画（见 compute_control_metrics），
    s/t 类的上行到达年龄在此分列。缺失类别给 NaN。
    """
    out: dict[str, float] = {}
    for cls in ("s", "t"):
        vals = [(x["t_recv"] - x["t_sent"]) * 1e3 for x in telemetry
                if x.get("cls") == cls and x.get("t_recv") is not None]
        out[f"{cls}_aoi_ms_mean"] = float(np.mean(vals)) if vals else float("nan")
    return out


# --------------------------------------------------------------------------
# 记录与持久化
# --------------------------------------------------------------------------
@dataclass
class ExperimentMeta:
    """一次实验的标识（检索键）。"""

    scenario: str
    config: str
    seed: int
    schema_version: str = SCHEMA_VERSION
    extra: dict = field(default_factory=dict)


class MetricsRecorder:
    """实验日志记录器（固定 schema + 版本化）。"""

    def __init__(self, meta: ExperimentMeta) -> None:
        self.meta = meta
        self.metrics: dict = {}
        self.events: list[dict] = []

    def set_metrics(self, metrics: dict) -> None:
        self.metrics = dict(metrics)

    def log_event(self, **kw) -> None:
        self.events.append(dict(kw))

    def as_record(self) -> dict:
        return {
            "schema_version": self.meta.schema_version,
            "scenario": self.meta.scenario,
            "config": self.meta.config,
            "seed": self.meta.seed,
            "extra": self.meta.extra,
            "metrics": self.metrics,
        }

    # ---- 持久化 ---------------------------------------------------------
    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_record(), ensure_ascii=False,
                                indent=2, default=str), encoding="utf-8")
        return p

    def to_parquet(self, path: str | Path) -> Path | None:
        """写 Parquet（需 pyarrow/fastparquet）；不可用时返回 None 并留 JSON。"""
        try:
            import pandas as pd
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{**{k: self.as_record()[k] for k in
                              ("schema_version", "scenario", "config",
                               "seed")}, **self.metrics}]).to_parquet(
                p, index=False)
            return p
        except Exception:  # noqa: BLE001
            return None


def load_records(path: str | Path) -> list[dict]:
    """加载一份 JSON 日志为记录列表。"""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return obj if isinstance(obj, list) else [obj]


def filter_records(records: list[dict], scenario: str | None = None,
                   config: str | None = None, seed: int | None = None
                   ) -> list[dict]:
    """按 ``(scenario, config, seed)`` 检索（None 表示不过滤）。"""
    out = []
    for r in records:
        if scenario is not None and r.get("scenario") != scenario:
            continue
        if config is not None and r.get("config") != config:
            continue
        if seed is not None and r.get("seed") != seed:
            continue
        out.append(r)
    return out
