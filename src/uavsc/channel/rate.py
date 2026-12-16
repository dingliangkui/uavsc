"""速率档位过程 r(t) 与迟滞机制（W2.3，对应约束 C5）。

对应排期任务 2.3：离散档位 R={400,600,1200,2400} bps 的分段常值过程；
降档/升档由仰角门限 + C/N0 门限 + 迟滞三重判据驱动；
必须验证「无迟滞会抖档、有迟滞切换次数下降」。

三重判据的分工
--------------
1. **仰角门限** —— 几何判据。仰角低 → 斜距长、大气衰减小信噪比、
   遮挡与多径概率高 → 只能低速。
2. **C/N0 门限** —— 解调判据。门限含工程保护余量（约 10 dB），
   用于吸收雨衰、指向误差与多径等未建模损耗。
3. **迟滞** —— 抑制抖档。升档须越过 ``thr + hyst``，
   降档须跌破 ``thr − hyst``；滞环带内保持当前档位。

合成规则：``可达档位 = min(仰角判据档位, C/N0 判据档位)``
——两个判据都必须满足，取更保守的一方。

抖档的代价（为什么迟滞是前提而非优化）
--------------------------------------
C/N0 由有限带宽估计得到，存在 ±1 dB 量级起伏（``cn0_noise_std_db``）。
在门限附近，无迟滞会使档位逐时隙跳变，每次跳变都伴随重配开销与
业务中断——在极窄带场景下，一次重配就可能吃掉一整帧的传输时间。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RateConfig:
    """档位选择参数。三个 tuple 按位置一一对应。"""

    tiers_bps: tuple[float, ...] = (400.0, 600.0, 1200.0, 2400.0)
    el_thresholds_deg: tuple[float, ...] = (10.0, 15.0, 25.0, 40.0)
    cn0_thresholds_db_hz: tuple[float, ...] = (45.0, 49.0, 52.0, 55.0)
    hysteresis_db: float = 1.5
    hysteresis_deg: float = 2.0
    none_code: float = 0.0        # 不可用时的输出值

    def __post_init__(self) -> None:
        n = len(self.tiers_bps)
        if not (len(self.el_thresholds_deg) == len(self.cn0_thresholds_db_hz) == n):
            raise ValueError("tiers / el_thresholds / cn0_thresholds 长度必须一致")
        if list(self.tiers_bps) != sorted(self.tiers_bps):
            raise ValueError("tiers_bps 必须升序")
        if list(self.el_thresholds_deg) != sorted(self.el_thresholds_deg):
            raise ValueError("el_thresholds_deg 必须升序")
        if list(self.cn0_thresholds_db_hz) != sorted(self.cn0_thresholds_db_hz):
            raise ValueError("cn0_thresholds_db_hz 必须升序")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RateConfig":
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        r = doc.get("rate_selection")
        if not r:
            return cls()
        return cls(
            tiers_bps=tuple(float(x) for x in r["tiers_bps"]),
            el_thresholds_deg=tuple(float(x) for x in r["el_thresholds_deg"]),
            cn0_thresholds_db_hz=tuple(
                float(x) for x in r["cn0_thresholds_db_hz"]),
            hysteresis_db=float(r.get("hysteresis_db", 1.5)),
            hysteresis_deg=float(r.get("hysteresis_deg", 2.0)),
        )

    @property
    def n_tiers(self) -> int:
        return len(self.tiers_bps)


def _idx_above(value: float, thresholds: tuple[float, ...]) -> int:
    """满足 ``value ≥ thr[i]`` 的最高 i；都不满足返回 −1。"""
    idx = -1
    for i, t in enumerate(thresholds):
        if value >= t:
            idx = i
    return idx


def _cap_index(el: float, cn0: float, thr_el: tuple[float, ...],
               thr_cn0: tuple[float, ...]) -> int:
    """无迟滞可达档位索引 = min(仰角判据, C/N0 判据)。"""
    return min(_idx_above(el, thr_el), _idx_above(cn0, thr_cn0))


def select_rate(el_deg: np.ndarray, cn0_db_hz: np.ndarray,
                cfg: RateConfig, hysteresis: bool = True) -> np.ndarray:
    """生成档位序列（bps）。

    Parameters
    ----------
    el_deg, cn0_db_hz:
        逐时隙的仰角（度）与 C/N0（dBHz）。NaN 视为不可用。
    cfg:
        档位与门限配置。
    hysteresis:
        ``False`` 为对照组（无迟滞，``r(t)`` 直接由双判据决定）。

    迟滞语义（``hysteresis=True``）::

        升档   ∃ j>cur : el ≥ el_thr[j]+hyst_deg  且  cn0 ≥ cn0_thr[j]+hyst_db
        降档   el < el_thr[cur]−hyst_deg  或  cn0 < cn0_thr[cur]−hyst_db
        否则   保持 cur 不变（滞环带）
    """
    el = np.asarray(el_deg, dtype=np.float64)
    cn0 = np.asarray(cn0_db_hz, dtype=np.float64)
    if el.shape != cn0.shape:
        raise ValueError("el_deg 与 cn0_db_hz 形状必须一致")

    tiers = cfg.tiers_bps
    thr_el = cfg.el_thresholds_deg
    thr_cn0 = cfg.cn0_thresholds_db_hz
    hd = cfg.hysteresis_deg if hysteresis else 0.0
    hb = cfg.hysteresis_db if hysteresis else 0.0

    out = np.full(el.size, cfg.none_code, dtype=np.float64)
    if el.size == 0:
        return out

    cur = _cap_index(el[0], cn0[0], thr_el, thr_cn0)
    out[0] = tiers[cur] if cur >= 0 else cfg.none_code

    for k in range(1, el.size):
        e, c = float(el[k]), float(cn0[k])
        if not (np.isfinite(e) and np.isfinite(c)):
            cur = -1
            out[k] = cfg.none_code
            continue
        if cur < 0:                       # 从不可用恢复：按无迟滞规则重选
            cur = _cap_index(e, c, thr_el, thr_cn0)
            out[k] = tiers[cur] if cur >= 0 else cfg.none_code
            continue

        # ① 尝试升档：取满足滞环余量的最高档
        best = cur
        for j in range(cur + 1, cfg.n_tiers):
            if e >= thr_el[j] + hd and c >= thr_cn0[j] + hb:
                best = j
        if best > cur:
            cur = best
            out[k] = tiers[cur]
            continue

        # ② 尝试降档：跌破当前档的滞环下沿才降
        if e < thr_el[cur] - hd or c < thr_cn0[cur] - hb:
            cur = _cap_index(e, c, thr_el, thr_cn0)
            out[k] = tiers[cur] if cur >= 0 else cfg.none_code
            continue

        # ③ 滞环带内：保持
        out[k] = tiers[cur]
    return out


def count_switches(rates: np.ndarray) -> int:
    """档位序列的切换次数。"""
    r = np.asarray(rates, dtype=np.float64)
    if r.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(r) != 0))


def chatter_index(rates: np.ndarray, dt_s: float,
                  window_s: float = 5.0) -> float:
    """抖档指数（次/秒）：短窗内切换密度在全时段的均值。

    抖档 = 远短于业务时间尺度内反复跳档，故用滑动窗统计。
    """
    r = np.asarray(rates, dtype=np.float64)
    if r.size < 2 or dt_s <= 0:
        return 0.0
    changes = (np.diff(r) != 0).astype(np.float64)
    win = max(int(round(window_s / dt_s)), 1)
    if changes.size < win:
        return float(changes.sum()) / max(r.size * dt_s, 1e-9)
    csum = np.concatenate([[0.0], np.cumsum(changes)])
    counts = csum[win:] - csum[:-win]
    return float(np.mean(counts / (win * dt_s)))


def mean_tier_changes_per_min(rates: np.ndarray, dt_s: float) -> float:
    """每分钟平均档位切换次数。"""
    r = np.asarray(rates, dtype=np.float64)
    return count_switches(r) / max(r.size * dt_s / 60.0, 1e-9)


def tier_occupancy(rates: np.ndarray, cfg: RateConfig,
                   dt_s: float = 1.0) -> list[dict]:
    """各档位的驻留统计（时长、占比），供报告中的"档位画像"。"""
    r = np.asarray(rates, dtype=np.float64)
    total = max(r.size * dt_s, 1e-9)
    rows = []
    for t in cfg.tiers_bps:
        mask = r == t
        sec = float(np.count_nonzero(mask) * dt_s)
        rows.append({"tier_bps": float(t), "seconds": sec,
                     "fraction": sec / total})
    sec0 = float(np.count_nonzero(r <= 0) * dt_s)
    rows.append({"tier_bps": 0.0, "seconds": sec0, "fraction": sec0 / total})
    return rows


def compare_hysteresis(el_deg: np.ndarray, cn0_db_hz: np.ndarray,
                       cfg: RateConfig, dt_s: float = 1.0) -> list[dict]:
    """迟滞开/关对照——任务 2.3 的核心验收实验。

    须能观察到：关迟滞时切换次数显著更高、抖档指数更高。
    """
    rows = []
    base_n = None
    for flag in (False, True):
        rates = select_rate(el_deg, cn0_db_hz, cfg, hysteresis=flag)
        n = count_switches(rates)
        if base_n is None:
            base_n = n
        valid = rates[rates > 0]
        rows.append({
            "hysteresis": flag,
            "n_switch": n,
            "switch_per_min": mean_tier_changes_per_min(rates, dt_s),
            "chatter_per_s": chatter_index(rates, dt_s),
            "reduction_pct": 0.0 if not base_n else (1.0 - n / base_n) * 100.0,
            "mean_rate_bps": float(valid.mean()) if valid.size else 0.0,
            "unavailable_frac": float(np.mean(rates <= 0)),
        })
    return rows
