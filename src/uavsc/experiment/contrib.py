"""W7.6 贡献度分离与显著性检验。

要回答的问题
------------
(a) 组比 (b)(c) 好，这个"好"能不能拆开归因？具体要分离两件事：

1. **端侧语义提炼**的贡献（把 63933 bps 压到 584 bps 量级）；
2. **保障型联合分配**的贡献（在线、queue-aware、硬约束不放松）。

以及一个更关键的判断：这两项是**可加**的，还是**互补**的？

2×2 因子分解
------------
===============  ============  ==============
                alloc=lyap    alloc=static
===============  ============  ==============
**distill=S2**   (a)           (d1)
**distill=S0**   (d2)          (c)
===============  ============  ==============

* 语义主效应 = ``[(a−d2) + (d1−c)] / 2``
* 分配主效应 = ``[(a−d1) + (d2−c)] / 2``
* 交互效应   = ``(a−d1) − (d2−c)``   （恒等于 ``(a−d2) − (d1−c)``）

交互效应 > 0 的含义：两项机制**互补**——单独任一项都拿不到 (a) 的效果。
这是本论文创新点二的核心论断，必须给出数值与显著性，不能只给结论。

统计口径（为什么不用简单 t 检验）
--------------------------------
逐时隙效用序列是**强时间相关**的（切换周期 15 s、档位驻留数十秒），
把 1200 个时隙当 1200 个独立样本会严重高估显著性。本模块用两种更稳的口径：

* **分段配对检验**：把轨迹切成若干等长段（默认 8 段 ×150 s），
  以**段均值**为配对样本做 Wilcoxon 符号秩检验（不要求正态）；
* **移动块自助法**（moving-block bootstrap）：以切换周期量级的块长
  （默认 15 s）重抽样，给出差值的置信区间，保留时间相关结构。

两者结论一致才算显著。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

__all__ = ["ContrastResult", "factorial_decomposition", "paired_delta",
           "segment_means", "block_bootstrap_ci", "wilcoxon_paired",
           "contrast", "contribution_table"]

#: 默认块长（s）：取切换周期 15 s，保证块内相关、块间近似独立
DEFAULT_BLOCK_S: float = 15.0
#: 默认分段数：8 段 × 150 s
DEFAULT_N_SEG: int = 8


@dataclass
class ContrastResult:
    """一次配对对比的结果。"""

    a: str
    b: str
    metric: str
    mean_a: float
    mean_b: float
    delta: float                 # mean_a − mean_b
    rel_gain: float | None       # delta / mean_b（mean_b ≠ 0 时）
    ci_lo: float
    ci_hi: float
    wilcoxon_stat: float | None
    wilcoxon_p: float | None
    n_segments: int
    significant: bool            # CI 不含 0 且 Wilcoxon p < alpha
    alpha: float = 0.05
    note: str = ""

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dict__}


def paired_delta(hist_a: dict, hist_b: dict, key: str = "obj"
                 ) -> np.ndarray:
    """两组逐时隙指标的配对差值序列。"""
    a = np.asarray(hist_a.get(key, []), dtype=np.float64)
    b = np.asarray(hist_b.get(key, []), dtype=np.float64)
    n = int(min(a.size, b.size))
    return (a[:n] - b[:n]) if n else np.zeros(0)


def segment_means(x: np.ndarray, n_seg: int = DEFAULT_N_SEG) -> np.ndarray:
    """把序列切成 ``n_seg`` 段，返回各段均值（作为配对样本）。"""
    if x.size == 0:
        return np.zeros(0)
    k = max(1, int(n_seg))
    edges = np.linspace(0, x.size, k + 1).astype(int)
    return np.array([x[edges[i]:edges[i + 1]].mean()
                     for i in range(k) if edges[i + 1] > edges[i]])


def block_bootstrap_ci(x: np.ndarray, *, block: int = 15,
                       n_boot: int = 2000, alpha: float = 0.05,
                       seed: int = 20261012) -> tuple[float, float]:
    """移动块自助法（moving-block bootstrap）给出的均值置信区间。

    块长默认 15（时隙），与切换周期同量级；整段序列被切成不重叠块后
    **有放回**重抽，保留块内的时间相关结构。
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return (0.0, 0.0)
    b = int(max(1, min(block, x.size)))
    n_blocks = int(np.ceil(x.size / b))
    starts = np.arange(0, max(1, x.size - b + 1))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        pick = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([x[s:s + b] for s in pick])
        means[i] = sample[:x.size].mean()
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def wilcoxon_paired(d_seg: np.ndarray) -> tuple[float | None, float | None]:
    """分段配对 Wilcoxon 符号秩检验。

    样本量过小（<5）或差值全零时返回 ``(None, None)``——此时**不能**
    声称显著，调用方须如实标注。
    """
    d = np.asarray(d_seg, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size < 5 or np.allclose(d, 0.0):
        return None, None
    try:
        st, pv = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    except ValueError:
        return None, None
    return float(st), float(pv)


def contrast(res: dict, a: str, b: str, *, metric: str = "obj",
             hist_key: str = "obj", n_seg: int = DEFAULT_N_SEG,
             block_s: float = DEFAULT_BLOCK_S, n_boot: int = 2000,
             alpha: float = 0.05, seed: int = 20261012) -> ContrastResult:
    """一次完整的配对对比：点估计 + 块自助 CI + 分段 Wilcoxon。"""
    ra, rb = res[a], res[b]
    ha = ra.history if hasattr(ra, "history") else ra["history"]
    hb = rb.history if hasattr(rb, "history") else rb["history"]
    d = paired_delta(ha, hb, hist_key)
    ma = float(np.mean(ha.get(hist_key, [0.0])))
    mb = float(np.mean(hb.get(hist_key, [0.0])))
    lo, hi = block_bootstrap_ci(d, block=int(round(block_s)),
                                n_boot=n_boot, alpha=alpha, seed=seed)
    dseg = segment_means(d, n_seg)
    st, pv = wilcoxon_paired(dseg)
    ci_sig = (lo > 0.0) or (hi < 0.0)
    w_sig = (pv is not None and pv < alpha)
    note = ""
    if pv is None:
        note = "样本不足或差值恒为零，显著性无法判定（不得声称显著）"
    elif ci_sig != w_sig:
        note = ("两种口径结论不一致：块自助 CI 与分段 Wilcoxon 只有一个显著，"
                "按保守原则判为不显著")
    return ContrastResult(
        a=a, b=b, metric=metric, mean_a=ma, mean_b=mb,
        delta=ma - mb, rel_gain=((ma - mb) / mb) if abs(mb) > 1e-12 else None,
        ci_lo=lo, ci_hi=hi, wilcoxon_stat=st, wilcoxon_p=pv,
        n_segments=int(dseg.size), significant=bool(ci_sig and w_sig),
        alpha=alpha, note=note)


def factorial_decomposition(res: dict, metric: str = "deliverable_utility"
                            ) -> dict[str, float | None]:
    """2×2 因子分解（语义 × 分配）。

    Returns
    -------
    dict
        ``semantic_main`` / ``alloc_main`` / ``interaction`` / 各格点值。
        缺格点时返回 ``None``，由调用方如实标注"无法分解"。
    """
    cell: dict[tuple[str, str], float] = {}
    for r in res.values():
        v = getattr(r, metric) if hasattr(r, metric) else None
        if v is None:
            continue
        cell[(r.spec.distill, r.spec.alloc)] = float(v)
    a = cell.get(("S2", "lyap"))
    d1 = cell.get(("S2", "static"))
    d2 = cell.get(("S0", "lyap"))
    c = cell.get(("S0", "static"))
    if None in (a, d1, d2, c):
        return {"semantic_main": None, "alloc_main": None,
                "interaction": None, "cells": {f"{k[0]}|{k[1]}": v
                                               for k, v in cell.items()},
                "note": "2×2 格点不全，无法分解"}
    return {
        "cell_a": a, "cell_d1": d1, "cell_d2": d2, "cell_c": c,
        "semantic_main": ((a - d2) + (d1 - c)) / 2.0,
        "alloc_main": ((a - d1) + (d2 - c)) / 2.0,
        "interaction": (a - d1) - (d2 - c),
        "interaction_check": (a - d2) - (d1 - c),
        "total": a - c,
    }


def contribution_table(res: dict, *, pairs=(("a", "d1"), ("a", "d2"),
                                            ("a", "b"), ("a", "c"),
                                            ("d1", "c"), ("d2", "c")),
                       **kw) -> list[ContrastResult]:
    """批量配对对比，供结果表直接输出。"""
    out: list[ContrastResult] = []
    for x, y in pairs:
        if x in res and y in res:
            out.append(contrast(res, x, y, **kw))
    return out
