"""路径损耗、C/N0 与链路可用性 a(t)（W2.4，对应约束 C5）。

对应排期任务 2.4：自由空间路径损耗 + 大气衰减 + 多普勒频移；
输出链路可用性指示 a(t)∈{0,1}；与 2.2 的切换中断合并。

链路预算
--------
::

    EIRP  = P_tx + G_tx                       (dBW)
    FSPL  = 20lg(d[m]) + 20lg(f[Hz]) − 147.55  (dB)
    L_atm = L_zenith / sin(el)^w               (dB)
    N0    = 10lg(k·T)                          (dBW/Hz)
    C/N0  = EIRP + G_r − FSPL − L_atm − N0     (dBHz)

a(t) 的构成（三个条件**同时**满足）
-----------------------------------
1. ``el ≥ el_min``            —— 几何可见
2. ``C/N0 ≥ cn0_min``         —— 解调可行（取最低档的门限）
3. ``不在切换中断窗口内``        —— 约束 (C4)

三者缺一即 a(t)=0。这一分层让 W5 可以按"哪个条件失效"选择不同的
中断响应策略（仰角/质量不足 → 降档；切换中断 → 短时缓存补发）。

C/N0 测量噪声
-------------
真实系统的 C/N0 由有限带宽估计，存在 ±1 dB 起伏。本模块按
``cn0_noise_std_db`` 注入**可复现**的高斯噪声——它既是档位抖动的
物理来源（W2.3 迟滞实验的必要输入），也是 W4 失真注入的先验。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: 玻尔兹曼常数（J/K）
K_BOLTZMANN = 1.380649e-23
#: 光速（m/s）
C_LIGHT = 299792458.0
#: FSPL 公式常数：20·lg(4π/c)
_FSPL_CONST_DB = 20.0 * math.log10(4.0 * math.pi / C_LIGHT)   # ≈ −147.55


@dataclass(frozen=True)
class LinkConfig:
    """星地链路参数。"""

    freq_ghz: float = 2.0
    bandwidth_hz: float = 1.0e6
    tx_power_dbw: float = 2.0
    tx_gain_dbi: float = 0.0
    rx_gain_dbi: float = 10.0
    noise_temp_k: float = 700.0
    atm_zenith_db: float = 0.3
    atm_el_weight: float = 0.55
    cn0_noise_std_db: float = 0.0
    #: C/N0 估计噪声的相关时间（s）。真实 C/N0 由有限带宽估计得到，
    #: 估计窗通常为几十至几百毫秒，故噪声不是逐采样点独立的。
    #: 取 0 表示白噪声（不推荐——会高估抖动频率）。
    cn0_noise_corr_s: float = 0.2

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LinkConfig":
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        lk = doc["link"]
        return cls(
            freq_ghz=float(lk["freq_ghz"]),
            bandwidth_hz=float(lk.get("bandwidth_hz", 1e6)),
            tx_power_dbw=float(lk["tx_power_dbw"]),
            tx_gain_dbi=float(lk["tx_gain_dbi"]),
            rx_gain_dbi=float(lk["rx_gain_dbi"]),
            noise_temp_k=float(lk["noise_temp_k"]),
            atm_zenith_db=float(lk["atm_zenith_db"]),
            atm_el_weight=float(lk.get("atm_el_weight", 0.55)),
            cn0_noise_std_db=float(lk.get("cn0_noise_std_db", 0.0)),
            cn0_noise_corr_s=float(lk.get("cn0_noise_corr_s", 0.2)),
        )

    @property
    def eirp_dbw(self) -> float:
        return self.tx_power_dbw + self.tx_gain_dbi

    @property
    def noise_density_dbw_hz(self) -> float:
        """N0 = 10·lg(k·T)，单位 dBW/Hz。"""
        return 10.0 * math.log10(K_BOLTZMANN * self.noise_temp_k)


def free_space_path_loss_db(range_km: np.ndarray,
                            freq_ghz: float = 2.0) -> np.ndarray:
    """自由空间路径损耗（dB）。"""
    d_m = np.asarray(range_km, dtype=np.float64) * 1e3
    d_safe = np.where(d_m > 0, d_m, 1.0)
    return (20.0 * np.log10(d_safe)
            + 20.0 * math.log10(freq_ghz * 1e9)
            + _FSPL_CONST_DB)


def atmospheric_loss_db(el_deg: np.ndarray,
                        cfg: LinkConfig) -> np.ndarray:
    """大气衰减（dB）：``L_zenith / sin(el)^w``。

    低仰角时路径穿越大气更厚，衰减显著增大；仰角 <0 时给大值兜底。
    """
    el = np.asarray(el_deg, dtype=np.float64)
    sin_el = np.sin(np.radians(np.clip(el, 0.5, 90.0)))
    return cfg.atm_zenith_db / np.power(sin_el, cfg.atm_el_weight)


def _ar1_noise(n: int, std_db: float, dt_s: float,
               corr_s: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1) 相关高斯噪声（单位 dB）。

    ``x[k] = ρ·x[k−1] + √(1−ρ²)·w[k]``，``ρ = exp(−Δt/τ)``。

    用 AR(1) 而非白噪声是必要的：C/N0 由有限带宽估计得到，相邻估计
    之间存在相关性。若用白噪声，档位会在每个采样点上独立抖动，
    把切换次数高估 1–2 个数量级（W2.3 实测：白噪声下无迟滞切换
    482 次/分，AR(1) 下降至合理量级）。
    """
    if n <= 0 or std_db <= 0:
        return np.zeros(max(n, 0), dtype=np.float64)
    rho = float(np.exp(-dt_s / corr_s)) if corr_s > 0 else 0.0
    w = rng.normal(0.0, std_db, n)
    if rho <= 0.0:
        return w
    b = [math.sqrt(1.0 - rho * rho)]
    a = [1.0, -rho]
    try:
        from scipy.signal import lfilter

        x = lfilter(b, a, w)
    except Exception:                       # noqa: BLE001 — scipy 缺失时退化为递归
        x = np.empty(n, dtype=np.float64)
        x[0] = w[0]
        for k in range(1, n):
            x[k] = rho * x[k - 1] + math.sqrt(1.0 - rho * rho) * w[k]
    # 递归项的稳态方差略小于 std²，做一次归一化使标准差回到 std_db
    s = float(np.std(x))
    if s > 0:
        x = x * (std_db / s)
    return x


def cn0_db_hz(range_km: np.ndarray, el_deg: np.ndarray, cfg: LinkConfig,
              rng: np.random.Generator | None = None,
              noise_std_db: float | None = None,
              dt_s: float | None = None,
              corr_s: float | None = None) -> np.ndarray:
    """载噪比密度 C/N0（dBHz），可选注入相关测量噪声。

    Parameters
    ----------
    range_km, el_deg:
        斜距（km）与仰角（度），由 :mod:`uavsc.traj.orbit` 提供。
    rng:
        随机数生成器；``None`` 时不加噪声。
    noise_std_db:
        噪声标准差；``None`` 时取 ``cfg.cn0_noise_std_db``。
    dt_s, corr_s:
        采样步长与噪声相关时间；``dt_s`` 为 ``None`` 时退化为白噪声。
    """
    fspl = free_space_path_loss_db(range_km, cfg.freq_ghz)
    atm = atmospheric_loss_db(el_deg, cfg)
    cn0 = (cfg.eirp_dbw
           + cfg.rx_gain_dbi
           - fspl
           - atm
           - cfg.noise_density_dbw_hz)
    std = cfg.cn0_noise_std_db if noise_std_db is None else noise_std_db
    corr = cfg.cn0_noise_corr_s if corr_s is None else corr_s
    if rng is not None and std > 0:
        n = int(np.size(cn0))
        if dt_s is not None and dt_s > 0 and corr > 0:
            noise = _ar1_noise(n, std, dt_s, corr, rng).reshape(np.shape(cn0))
        else:
            noise = rng.normal(0.0, std, size=np.shape(cn0))
        cn0 = cn0 + noise
    return cn0


def link_availability(el_deg: np.ndarray, cn0: np.ndarray,
                      outage_mask: np.ndarray,
                      el_min_deg: float, cn0_min_db_hz: float
                      ) -> np.ndarray:
    """链路可用性 a(t) ∈ {False, True}（三个条件同时满足）。

    Returns
    -------
    ndarray of bool
    """
    el = np.asarray(el_deg, dtype=np.float64)
    c = np.asarray(cn0, dtype=np.float64)
    out = np.asarray(outage_mask, dtype=bool)
    return (el >= el_min_deg) & (c >= cn0_min_db_hz) & (~out)


def availability_breakdown(el_deg: np.ndarray, cn0: np.ndarray,
                           outage_mask: np.ndarray,
                           el_min_deg: float, cn0_min_db_hz: float
                           ) -> dict:
    """可用性失效归因：各条件单独与联合造成的不可用占比。

    这一分解对 W5 的中断响应策略选择是直接输入——
    "因为几何不可见"与"因为切换中断"需要完全不同的处置。
    """
    el = np.asarray(el_deg, dtype=np.float64)
    c = np.asarray(cn0, dtype=np.float64)
    out = np.asarray(outage_mask, dtype=bool)
    n = max(el.size, 1)
    fail_el = el < el_min_deg
    fail_cn0 = c < cn0_min_db_hz
    a = (~fail_el) & (~fail_cn0) & (~out)
    return {
        "n_slot": int(el.size),
        "available_frac": float(np.count_nonzero(a) / n),
        "fail_elevation_frac": float(np.count_nonzero(fail_el) / n),
        "fail_cn0_frac": float(np.count_nonzero(fail_cn0) / n),
        "fail_outage_frac": float(np.count_nonzero(out) / n),
        # 归因（互斥）：优先级 中断 > 仰角 > C/N0
        "cause_outage_frac": float(np.count_nonzero(out & (~fail_el)) / n),
        "cause_elevation_frac": float(np.count_nonzero(
            (~out) & fail_el) / n),
        "cause_cn0_frac": float(np.count_nonzero(
            (~out) & (~fail_el) & fail_cn0) / n),
    }


def link_budget_table(cfg: LinkConfig, ranges_km: tuple[float, ...] = (
        600.0, 880.0, 1215.0, 1930.0)) -> list[dict]:
    """链路预算表：给定若干斜距，列出 FSPL 与无衰减/含衰减的 C/N0。

    斜距默认取 W2.1 几何中的四个特征点（过顶 600 km、40°/25°/10° 仰角）。
    """
    rows = []
    n0 = cfg.noise_density_dbw_hz
    for d in ranges_km:
        fspl = float(free_space_path_loss_db(np.array([d]), cfg.freq_ghz)[0])
        cn0_clean = cfg.eirp_dbw + cfg.rx_gain_dbi - fspl - n0
        rows.append({
            "range_km": float(d),
            "fspl_db": fspl,
            "eirp_dbw": cfg.eirp_dbw,
            "n0_dbw_hz": n0,
            "cn0_no_atm_db_hz": cn0_clean,
        })
    return rows


def doppler_consistency(el_deg: np.ndarray, doppler_hz: np.ndarray,
                        dt_s: float = 1.0) -> dict:
    """多普勒与仰角序列的自洽性检查（W2.4 验收项之一）。

    物理约束：
      * 仰角升高（趋近过顶）时径向速度趋近 0 → 多普勒趋近 0；
      * 仰角序列的极值点应与多普勒的过零点在时间上对齐。

    本函数返回对齐误差（秒）与相关系数，用于判断两序列是否自洽。
    """
    el = np.asarray(el_deg, dtype=np.float64)
    fd = np.asarray(doppler_hz, dtype=np.float64)
    if el.size < 3:
        return {"ok": False, "reason": "样本不足"}
    i_el_max = int(np.argmax(el))
    # 多普勒绝对值最小的点（过零）
    i_fd_zero = int(np.argmin(np.abs(fd)))
    offset_s = abs(i_el_max - i_fd_zero) * dt_s
    # 相关系数：仰角与 |多普勒| 应负相关（过顶时多普勒最小）
    if np.std(el) > 0 and np.std(fd) > 0:
        corr = float(np.corrcoef(el, np.abs(fd))[0, 1])
    else:
        corr = float("nan")
    return {
        "ok": True,
        "i_el_max": i_el_max,
        "i_doppler_zero": i_fd_zero,
        "align_offset_s": offset_s,
        "corr_el_abs_doppler": corr,
        "consistent": offset_s <= 5.0 and (not np.isfinite(corr) or corr < 0),
    }
