"""W4.5 经验度量兜底方案（纯查表法）。

按开题报告第六章风险表"理论化难度大"的应对：**同时**给出一个纯经验的
查表映射，保证工程实现路径可行；理论式（:mod:`distortion_map`）作为论文
亮点而非前置门槛。两者在标定范围内的偏差由 :func:`compare` 量化。

查表法：给定 (失真类型, 取值)，在标定网格上线性插值；超出网格则取最近端点
（外推不安全，故不外推）。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from uavsc.shared.distortion_map import DEFAULT_COEFFICIENTS, \
    MapCoefficients, predict

__all__ = [
    "EmpiricalMap",
    "TABLE_KEYS",
    "compare",
    "load_empirical_map",
]

#: 查表默认覆盖的指标
TABLE_KEYS = ("command_success_rate", "report_interval_compliance",
              "closed_loop_period_ms_mean", "waypoint_error_m_mean",
              "spatiotemporal_integrity")


class EmpiricalMap:
    """经验查表映射（线性插值 + 端点截断）。"""

    def __init__(self, grid: dict[str, dict[str, np.ndarray]]) -> None:
        # grid: kind -> {"x": ndarray, metric -> ndarray}
        self.grid = grid

    # ---- 构造 -----------------------------------------------------------
    @classmethod
    def from_summary_csv(cls, path: str | Path,
                         keys: tuple[str, ...] = TABLE_KEYS
                         ) -> "EmpiricalMap":
        rows = list(csv.DictReader(Path(path).read_text(
            encoding="utf-8").splitlines()))
        grid: dict[str, dict[str, list]] = {}
        for r in rows:
            kind = r["distortion"]
            g = grid.setdefault(kind, {"x": [], **{k: [] for k in keys}})
            g["x"].append(float(r["value"]))
            for k in keys:
                # 兼容三种列名：汇总表 k_avg / k_mean，交付表 k
                col = (f"{k}_avg" if f"{k}_avg" in r else
                       f"{k}_mean" if f"{k}_mean" in r else k)
                v = r.get(col, "")
                g[k].append(float(v) if v not in ("", "nan") else float("nan"))
        out = {}
        for kind, g in grid.items():
            order = np.argsort(g["x"])
            d = {"x": np.asarray(g["x"])[order]}
            for k in keys:
                d[k] = np.asarray(g[k])[order]
            out[kind] = d
        return cls(out)

    # ---- 查询 -----------------------------------------------------------
    def predict(self, kind: str, value: float,
                keys: tuple[str, ...] = TABLE_KEYS) -> dict:
        if kind not in self.grid:
            raise KeyError(f"经验表无该失真类型 {kind}")
        g = self.grid[kind]
        x = g["x"]
        out = {}
        for k in keys:
            y = g[k]
            mask = np.isfinite(y)
            if not mask.any():
                out[k] = float("nan")
                continue
            out[k] = float(np.interp(value, x[mask], y[mask]))
        return out

    def coverage(self) -> dict:
        return {kind: [float(g["x"].min()), float(g["x"].max())]
                for kind, g in self.grid.items()}

    # ---- 持久化 ---------------------------------------------------------
    def to_csv(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for kind, g in self.grid.items():
            for i, x in enumerate(g["x"]):
                row = {"distortion": kind, "value": float(x), "source": "scan"}
                for k in TABLE_KEYS:
                    row[k] = float(g[k][i]) if np.isfinite(g[k][i]) else ""
                rows.append(row)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["distortion", "value", "source"]
                               + list(TABLE_KEYS))
            w.writeheader()
            w.writerows(rows)
        return p


def load_empirical_map(path: str | Path) -> EmpiricalMap:
    return EmpiricalMap.from_summary_csv(path)


def compare(emp: EmpiricalMap, coeffs: MapCoefficients | None = None,
            kinds: tuple[str, ...] = ("loss", "quant", "latency", "offset")
            ) -> dict:
    """量化"理论式 vs 经验式"在标定范围内的偏差（4.5 验收）。"""
    c = coeffs or DEFAULT_COEFFICIENTS
    out = {}
    for kind in kinds:
        if kind not in emp.grid:
            continue
        xs = emp.grid[kind]["x"]
        devs = []
        for x in xs:
            e = emp.predict(kind, float(x),
                            keys=("command_success_rate",
                                  "report_interval_compliance"))
            t = predict(kind, float(x), c)
            for k in ("command_success_rate", "report_interval_compliance"):
                if np.isfinite(e.get(k, np.nan)):
                    devs.append(abs(t[k] - e[k]))
        out[kind] = {
            "n_points": int(len(xs)),
            "max_abs_dev": float(max(devs)) if devs else float("nan"),
            "mean_abs_dev": float(np.mean(devs)) if devs else float("nan"),
        }
    out["applicable_range"] = emp.coverage()
    out["note"] = ("经验式仅在标定网格内有效，不外推；理论式在网格外给机理外推，"
                   "二者在网格内偏差即上述数值。")
    return out
