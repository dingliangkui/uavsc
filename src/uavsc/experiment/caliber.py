"""W1 三口径码率的单一数据源（S0 / S1 / S2）。

为什么要有这个模块
------------------
W7 的对照实验把"**码率口径**"当作机制变量之一（见 ``fair.py``）：
(a)/(d1) 用语义提炼后的 S2 口径，(b) 用比特级压缩的 S1 口径，
(c)/(d2) 用无压缩的 S0 口径（d2 是"仅保障型分配、无语义提炼"消融组，
其语义侧必须与 (c) 同为 S0，(a)−(d2) 才能归因到语义提炼一项）。
这三个数值必须**从 W1 的实测结果读取**，
不能在 W7 里另写一份——否则四组对照的带宽基线就不一致了。

数据源：``result/tables/semantic_budget.csv``（由 ``scripts/ulog_stats.py`` 产出，
全量 10 份日志实测）。

三口径的含义
------------
========  ==================================================
口径       含义
========  ==================================================
S0        不提炼、全字段上报（基线）—— 对应 (c) 无语义基线
S1        删除全部 required=False 字段（语义等价裁剪）—— 对应 (b) 比特级压缩
S2        浮点量化为精简整数语义码 + 事件触发 —— 对应 (a)/(d1) 端侧提炼
========  ==================================================
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CaliberSpec", "CALIBERS", "caliber_rates", "s2_b_s2"]

#: 口径顺序（报告与图表统一按此排列）
CALIBERS: tuple[str, ...] = ("S0", "S1", "S2")

#: CSV 策略名 → 口径键
_CSV_KEY = {"S0_raw": "S0", "S1_drop_optional": "S1",
            "S2_semantic_digest": "S2"}

_DEFAULT_CSV = (Path(__file__).resolve().parents[3]
                / "result" / "tables" / "semantic_budget.csv")


@dataclass(frozen=True)
class CaliberSpec:
    """一个码率口径的逐业务净荷（bps）。"""

    key: str
    name: str
    description: str
    c_bps: float
    s_bps: float
    t_bps: float

    @property
    def rates(self) -> dict[str, float]:
        return {"c": self.c_bps, "s": self.s_bps, "t": self.t_bps}

    @property
    def total_bps(self) -> float:
        return self.c_bps + self.s_bps + self.t_bps

    def __str__(self) -> str:  # pragma: no cover - 仅用于打印
        return (f"[{self.key}] c={self.c_bps:.1f} s={self.s_bps:.1f} "
                f"t={self.t_bps:.1f} 合计={self.total_bps:.1f} bps")


def caliber_rates(path: str | Path | None = None) -> dict[str, CaliberSpec]:
    """读取三口径码率（W1 实测）。"""
    p = Path(path) if path else _DEFAULT_CSV
    if not p.exists():
        raise FileNotFoundError(
            f"未找到 W1 码率口径表 {p}；请先运行 "
            "`python scripts/ulog_stats.py data/raw --glob \"**/*.ulg\"`")
    out: dict[str, CaliberSpec] = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw = (row.get("策略") or "").strip()
            key = _CSV_KEY.get(raw)
            if key is None:
                continue
            out[key] = CaliberSpec(
                key=key, name=raw,
                description=(row.get("说明") or "").strip(),
                c_bps=float(row["c类bps"]), s_bps=float(row["s类bps"]),
                t_bps=float(row["t类bps"]))
    missing = [k for k in CALIBERS if k not in out]
    if missing:
        raise ValueError(f"码率口径表缺少 {missing}（文件：{p}）")
    return out


def s2_b_s2(path: str | Path | None = None) -> dict[str, float]:
    """S2 口径的逐业务码率（W5 的 ``classes[k].b_s2`` 必须与之一致）。

    刻意写成**函数**而非模块级常量：模块级读文件会让本包的 import
    依赖数据文件存在，进而把 ``uavsc.onboard.recovery`` 等下游模块一起拖垮。
    """
    return caliber_rates(path)["S2"].rates
