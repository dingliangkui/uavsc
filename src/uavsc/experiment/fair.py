"""W7.1 对照公平性保障。

要解决的问题
------------
四组对照（a / b / c / d1 / d2）要能支撑"机制 A 优于机制 B"的结论，
前提是**除机制变量外的一切都相同**。任何一处未受控的差异都会让结论
变成"拼参数"而非"拼机制"——这是对照实验最常见的失效模式。

本模块把"共享部分"收敛到**一个配置文件**（``params/w7_fair.yaml``），
四组都从它读取；机制变量单独放在各自的 arm 定义里。自检脚本
:func:`selfcheck_fairness` 逐项 diff 五组配置，报出**差异项清单**，
要求差异项恰好落在白名单（机制变量）内。

共享项（必须逐点相同）
----------------------
1. **L(t) 轨迹文件**：冻结版本 + 种子，四组读同一个文件；
2. **业务流量随机种子**：事件时刻与次数由 ``seed`` 决定，四组相同；
3. **有效算力预算** ``compute_tops``：1.5 TOPS（RK3588 实测档）；
4. **求解时隙与调度粒度** ``slot_s``：1 s；
5. **链路效率** ``eta``、开销系数、北斗参数；
6. **评价口径**：可投递效用（不可行时隙记 0，见 W6.1）。

机制变量（白名单，只允许这些不同）
----------------------------------
* ``distill``   端侧提炼口径：S0 不提炼 / S1 删字段 / S2 语义提炼；
* ``alloc``     分配机制：``lyap`` 保障型在线 / ``static`` 静态优先级；
* ``theta``     信源降频因子（仅 b 组可调，作为"工程做法"的调优参数）；
* ``phi_fixed`` 静态臂的固定保真度（离线调优得到，见 ``arms.tune_*``）。

复杂度预算对等
--------------
"同等复杂度预算"必须有量化口径，否则是空话。本模块定义：

* **在线预算**：每时隙决策耗时 ≤ ``online_budget_ms``（取 (a) 组实测 P99
  向上取整）。静态臂耗时近乎为零，其"省下的"在线预算**不得**兑换成
  额外的在线能力，只能兑换成**离线调优预算**；
* **离线预算**：离线网格评估次数 ≤ ``offline_budget_evals``，与 (a) 组
  配置库的离线求解量（96 配置）相当。静态臂与 b 组在此预算内调优。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

__all__ = ["FairConfig", "MECHANISM_KEYS", "SHARED_KEYS",
           "load_fair_config", "arm_diff", "selfcheck_fairness"]

_DEFAULT_YAML = (Path(__file__).resolve().parents[3]
                 / "params" / "w7_fair.yaml")

#: 允许在四组之间不同的键（机制变量白名单）
MECHANISM_KEYS: tuple[str, ...] = ("distill", "alloc", "theta", "phi_fixed",
                                   "label", "key", "note")

#: 必须逐点相同的键（共享项）
SHARED_KEYS: tuple[str, ...] = ("lt_version", "lt_seed", "traffic_seed",
                                "duration_s", "slot_s", "compute_tops",
                                "eta", "beidou_frame_bits_global",
                                "beidou_max_frames_per_min",
                                "utility_gauge", "online_budget_ms",
                                "offline_budget_evals")


@dataclass(frozen=True)
class FairConfig:
    """四组共享的对照环境配置（单一数据源）。"""

    lt_version: str = ""
    lt_seed: int = 20261012
    traffic_seed: int = 20261012
    duration_s: float = 600.0
    slot_s: float = 1.0
    compute_tops: float = 1.5
    eta: float = 0.9
    beidou_frame_bits_global: int = 560
    beidou_max_frames_per_min: float = 1.0
    utility_gauge: str = "deliverable"      # 可投递效用（不可行记 0）
    online_budget_ms: float = 12.0
    offline_budget_evals: int = 96

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in SHARED_KEYS}


def load_fair_config(path: str | Path | None = None) -> FairConfig:
    """读取共享配置。缺省文件不存在时返回内置默认值（仍可运行）。"""
    p = Path(path) if path else _DEFAULT_YAML
    if not p.exists():
        return FairConfig()
    with open(p, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    shared = raw.get("shared", raw)
    return FairConfig(**{k: v for k, v in shared.items()
                         if k in SHARED_KEYS})


def arm_diff(a: dict, b: dict, *,
             mechanism_keys=MECHANISM_KEYS) -> dict[str, list[str]]:
    """逐项 diff 两组配置，返回 ``{"mechanism": [...], "shared": [...]}``。

    ``shared`` 非空即说明公平性被破坏——这是一个**可自动判失败**的判据。
    """
    keys = sorted(set(a) | set(b))
    mech: list[str] = []
    shared: list[str] = []
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if _eq(va, vb):
            continue
        (mech if k in mechanism_keys else shared).append(k)
    return {"mechanism": mech, "shared": shared}


def selfcheck_fairness(arm_cfgs: dict[str, dict], *,
                       mechanism_keys=MECHANISM_KEYS) -> dict:
    """公平性自检：两两 diff，要求差异项只在机制白名单内。

    Returns
    -------
    dict
        ``ok``：全部 diff 的 shared 项为空；
        ``pairs``：逐对差异明细；``offending``：破坏公平性的对。
    """
    names = sorted(arm_cfgs)
    pairs: list[dict] = []
    offending: list[str] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            x, y = names[i], names[j]
            d = arm_diff(arm_cfgs[x], arm_cfgs[y],
                         mechanism_keys=mechanism_keys)
            pairs.append({"a": x, "b": y, **d})
            if d["shared"]:
                offending.append(f"{x} vs {y}: {d['shared']}")
    shared_all: dict[str, set] = {}
    for k in SHARED_KEYS:
        vals = {n: arm_cfgs[n].get(k) for n in names if k in arm_cfgs[n]}
        if vals:
            shared_all[k] = set(map(str, vals.values()))
    inconsistent = {k: sorted(v) for k, v in shared_all.items() if len(v) > 1}
    return {"ok": not offending and not inconsistent,
            "n_arms": len(names), "arms": names,
            "pairs": pairs, "offending": offending,
            "inconsistent_shared": inconsistent,
            "n_pairs_checked": len(pairs)}


def _eq(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12
    return a == b


@dataclass
class FairContext:
    """运行时上下文：把共享配置 + 冻结轨迹 + 参数打包，供各臂共用。"""

    cfg: FairConfig = field(default_factory=FairConfig)
    lt_path: str = ""
    traffic_path: str = ""
    params_path: str = ""
