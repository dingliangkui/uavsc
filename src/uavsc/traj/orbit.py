"""LEO 轨道与可见性模型（W2.1）。

对应排期任务 2.1：按 3GPP TR 38.821 建 LEO 轨道，计算仰角序列、
可见窗口、驻留时间，并对照文献 [17] 的 6.6 s（50 km 波束）/
132 s（1000 km 波束）量级。

模型选择
--------
采用**圆轨道 + 二体开普勒**，不做 J2 摄动：
W2 的目标是生成"量级正确、可复现"的链路状态过程 L(t)，
供四组对照共享；J2 引起的升交点进动（~1°/day）在单次 10 分钟
量级的服务窗口内可忽略（<0.01°），不影响仰角序列与切换时刻。

坐标变换链路::

    轨道平面 (u) ──R_z(-Ω)R_x(-i)──> ECI ──R_z(θ_g)──> ECEF ──> 就地 ENU

其中 θ_g 取简化格林尼治角 ``θ_g = ω_e·t``（t 自 0 起算）。
本模型只关心仰角的**相对变化**与可见窗口，绝对授时由 W4 的
时空基准完好性单独建模，故不做 GMST 历元修正。

驻留时间的两种口径（关键，勿混用）
----------------------------------
1. **可见窗口持续时间** ``service_window_s`` —— 仰角 ≥ 门限的时长，
   量级数分钟，决定"一个服务窗口内能传多少"。
2. **波束穿越时间** ``beam_dwell_time_s`` —— 星下点扫过波束直径的时长，
   量级数秒–百秒，是文献 [17] 对照的口径。

文献 [17] 的偏差来源（已在 ``dwell_comparison`` 中量化）：
其 50 km / 6.6 s 隐含速度 7576 m/s，与**轨道速度本身**（7561 m/s）
仅差 0.2%，说明 [17] 以卫星轨道速度估算，**未做地表投影、未扣地球自转**；
本模型的 6631 m/s 是严格的地面相对速度，两者偏差约 1.14 倍。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: 文献 [17] 的驻留时间对照值：波束直径(km) → 驻留时长(s)
LIT17_DWELL_S: dict[float, float] = {50.0: 6.6, 1000.0: 132.0}


@dataclass(frozen=True)
class OrbitConfig:
    """圆轨道参数。"""

    altitude_km: float = 600.0
    inclination_deg: float = 53.0
    raan_deg: float = 0.0
    u0_deg: float = 0.0
    gm_m3_s2: float = 3.986004418e14
    earth_radius_km: float = 6371.0
    earth_omega_rad_s: float = 7.2921159e-5

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OrbitConfig":
        """从 ``params/constellation.yaml`` 的 ``orbit`` 段构造。"""
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        o = doc["orbit"]
        return cls(
            altitude_km=float(o["altitude_km"]),
            inclination_deg=float(o["inclination_deg"]),
            raan_deg=float(o.get("raan_deg", 0.0)),
            u0_deg=float(o.get("u0_deg", 0.0)),
            gm_m3_s2=float(o["gm_m3_s2"]),
            earth_radius_km=float(o["earth_radius_km"]),
            earth_omega_rad_s=float(o["earth_omega_rad_s"]),
        )


@dataclass(frozen=True)
class GroundNode:
    """低空节点（无人机 / 监管锚点）的球面位置。"""

    lat_deg: float
    lon_deg: float
    alt_km: float = 0.0
    name: str = ""

    def ecef(self, earth_radius_km: float) -> np.ndarray:
        """ECEF 坐标（球近似，km）。球近似对低空节点的定位误差 <0.5%。"""
        phi = math.radians(self.lat_deg)
        lam = math.radians(self.lon_deg)
        r = earth_radius_km + self.alt_km
        return np.array([
            r * math.cos(phi) * math.cos(lam),
            r * math.cos(phi) * math.sin(lam),
            r * math.sin(phi),
        ])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GroundNode":
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        n = doc["node"]
        return cls(lat_deg=float(n["lat_deg"]), lon_deg=float(n["lon_deg"]),
                   alt_km=float(n.get("alt_km", 0.0)),
                   name=str(n.get("name", "")))


def sample_times(duration_s: float, dt_s: float = 1.0) -> np.ndarray:
    """均匀时间网格，含末端点，便于统计与绘图。"""
    if duration_s <= 0 or dt_s <= 0:
        raise ValueError("duration_s 与 dt_s 必须为正")
    n = int(round(duration_s / dt_s)) + 1
    return np.linspace(0.0, duration_s, n)


class CircularOrbit:
    """单颗 LEO 圆卫星相对固定地面节点的几何与可见性。"""

    def __init__(self, cfg: OrbitConfig, node: GroundNode) -> None:
        self.cfg = cfg
        self.node = node
        self._a_km = cfg.earth_radius_km + cfg.altitude_km

    # ---- 基本量 ---------------------------------------------------------
    @property
    def semi_major_km(self) -> float:
        return self._a_km

    @property
    def period_s(self) -> float:
        """轨道周期 T = 2π√(a³/GM)。"""
        a_m = self._a_km * 1e3
        return 2.0 * math.pi * math.sqrt(a_m ** 3 / self.cfg.gm_m3_s2)

    @property
    def mean_motion_rad_s(self) -> float:
        return 2.0 * math.pi / self.period_s

    @property
    def orbital_speed_m_s(self) -> float:
        """卫星在 ECI 中的轨道速度 v = n·a。"""
        return self.mean_motion_rad_s * self._a_km * 1e3

    @property
    def ground_track_speed_m_s(self) -> float:
        """星下点相对地面的速度（扣地球自转）。

        v_g = n·R − ω_e·R·cos(i)

        第一项是轨道速度在地表的投影，第二项是地球自转在轨迹
        东向分量上的扣除（倾角 i 决定其有效权重）。
        """
        r_m = self.cfg.earth_radius_km * 1e3
        proj = self.mean_motion_rad_s * r_m
        spin = (self.cfg.earth_omega_rad_s * r_m
                * math.cos(math.radians(self.cfg.inclination_deg)))
        return proj - spin

    # ---- 位置 -----------------------------------------------------------
    def eci_position(self, t_s: np.ndarray) -> np.ndarray:
        """ECI 位置（km），形状 ``(3, N)``。

        x = a·(cos u·cos Ω − sin u·cos i·sin Ω)
        y = a·(cos u·sin Ω + sin u·cos i·cos Ω)
        z = a·sin u·sin i
        """
        t = np.asarray(t_s, dtype=np.float64)
        u = math.radians(self.cfg.u0_deg) + self.mean_motion_rad_s * t
        inc = math.radians(self.cfg.inclination_deg)
        raan = math.radians(self.cfg.raan_deg)
        a = self._a_km
        cu, su = np.cos(u), np.sin(u)
        ci, si = math.cos(inc), math.sin(inc)
        cO, sO = math.cos(raan), math.sin(raan)
        x = a * (cu * cO - su * ci * sO)
        y = a * (cu * sO + su * ci * cO)
        z = a * (su * si)
        return np.vstack([x, y, z])

    def ecef_position(self, t_s: np.ndarray) -> np.ndarray:
        """ECEF 位置（km）。θ_g = ω_e·t。"""
        t = np.asarray(t_s, dtype=np.float64)
        eci = self.eci_position(t)
        theta = self.cfg.earth_omega_rad_s * t
        ct, st = np.cos(theta), np.sin(theta)
        x = eci[0] * ct + eci[1] * st
        y = -eci[0] * st + eci[1] * ct
        z = eci[2]
        return np.vstack([x, y, z])

    # ---- 几何量 ---------------------------------------------------------
    def _los_enu(self, t_s: np.ndarray) -> np.ndarray:
        """视线矢量在节点就地 ENU 下的分量（km），形状 ``(3, N)``。"""
        sat = self.ecef_position(t_s)
        gs = self.node.ecef(self.cfg.earth_radius_km)[:, None]
        rho = sat - gs
        phi = math.radians(self.node.lat_deg)
        lam = math.radians(self.node.lon_deg)
        sp, cp = math.sin(phi), math.cos(phi)
        sl, cl = math.sin(lam), math.cos(lam)
        # ECEF → ENU 的旋转（East/North/Up）
        east = np.array([-sl, cl, 0.0])
        north = np.array([-sp * cl, -sp * sl, cp])
        up = np.array([cp * cl, cp * sl, sp])
        return np.vstack([east @ rho, north @ rho, up @ rho])

    def elevation_deg(self, t_s: np.ndarray) -> np.ndarray:
        """仰角序列（度）。el = asin(Up / |ρ|)。"""
        enu = self._los_enu(t_s)
        rng = np.linalg.norm(enu, axis=0)
        rng_safe = np.where(rng > 0, rng, 1.0)
        sin_el = np.clip(enu[2] / rng_safe, -1.0, 1.0)
        return np.degrees(np.arcsin(sin_el))

    def slant_range_km(self, t_s: np.ndarray) -> np.ndarray:
        """斜距（km）。"""
        return np.linalg.norm(self._los_enu(t_s), axis=0)

    def doppler_hz(self, t_s: np.ndarray,
                   freq_ghz: float = 2.0) -> np.ndarray:
        """多普勒频移（Hz）：f_d = −(f/c)·(d|ρ|/dt)。

        对斜距序列做中心差分求径向速度；这是 W2.4 链路自洽性检查
        与 W3 时延补偿的输入。
        """
        t = np.asarray(t_s, dtype=np.float64)
        rng = self.slant_range_km(t)
        if rng.size < 2:
            return np.zeros_like(rng)
        dr = np.gradient(rng, t if t.size == rng.size else None)  # km/s
        c_km_s = 299792.458
        return -(freq_ghz * 1e9 / c_km_s) * dr

    # ---- 可见性 ---------------------------------------------------------
    def visible_mask(self, t_s: np.ndarray, el_min_deg: float) -> np.ndarray:
        """可见性指示：仰角 ≥ 门限。"""
        return self.elevation_deg(t_s) >= el_min_deg

    def service_windows(self, t_s: np.ndarray,
                        el_min_deg: float) -> list[tuple[float, float]]:
        """可见窗口列表 ``[(t_start, t_end), ...]``（秒）。

        上升沿开始、下降沿结束；截断在给定时间网格边界。
        """
        t = np.asarray(t_s, dtype=np.float64)
        mask = self.visible_mask(t, el_min_deg)
        if not mask.any():
            return []
        # 沿布尔序列找跳变
        d = np.diff(mask.astype(np.int8))
        starts = list(np.where(d == 1)[0] + 1)
        ends = list(np.where(d == -1)[0] + 1)
        if mask[0]:
            starts.insert(0, 0)
        if mask[-1]:
            ends.append(t.size)
        windows = []
        for s_i, e_i in zip(starts, ends):
            # 线性插值到门的精确穿越时刻（提升窗口时长精度）
            t0 = t[s_i] if s_i == 0 else _cross_time(
                t[s_i - 1], t[s_i], el_min_deg, self.elevation_deg)
            t1 = t[e_i - 1] if e_i >= t.size else _cross_time(
                t[e_i], t[e_i - 1], el_min_deg, self.elevation_deg)
            windows.append((float(t0), float(t1)))
        return windows

    def max_elevation_deg(self, t_s: np.ndarray, el_min_deg: float) -> float:
        """所有可见窗口内的最大仰角（度）；无可见窗口返回 nan。"""
        t = np.asarray(t_s, dtype=np.float64)
        mask = self.visible_mask(t, el_min_deg)
        if not mask.any():
            return float("nan")
        return float(np.max(self.elevation_deg(t)[mask]))

    # ---- 驻留时间（文献 [17] 对照口径）----------------------------------
    def beam_dwell_time_s(self, beam_km: float) -> float:
        """星下点扫过波束直径所需时间（秒）。"""
        return beam_km * 1e3 / self.ground_track_speed_m_s

    def beam_dwell_lit17_s(self, beam_km: float) -> float:
        """文献 [17] 口径：以**轨道速度**估算的波束驻留时间（秒）。

        复现 [17] 的 6.6 s / 132 s，用于偏差溯源对照。
        """
        return beam_km * 1e3 / self.orbital_speed_m_s

    def dwell_comparison(self,
                         beams: tuple[float, ...] = (50.0, 1000.0)
                         ) -> list[dict]:
        """本模型 vs 文献 [17] 的驻留时间对照表。

        每项含：波束直径、本模型值、文献值、偏差比、偏差归因。
        """
        out = []
        for b in beams:
            model = self.beam_dwell_time_s(b)
            lit = LIT17_DWELL_S.get(b, self.beam_dwell_lit17_s(b))
            out.append({
                "beam_km": b,
                "model_s": model,
                "lit17_s": lit,
                "ratio": model / lit if lit else float("nan"),
                "implied_speed_m_s": b * 1e3 / lit if lit else float("nan"),
            })
        return out

    def summary(self) -> dict:
        """几何汇总，供报告与测试直接引用。"""
        return {
            "altitude_km": self.cfg.altitude_km,
            "inclination_deg": self.cfg.inclination_deg,
            "semi_major_km": self.semi_major_km,
            "period_s": self.period_s,
            "period_min": self.period_s / 60.0,
            "orbital_speed_m_s": self.orbital_speed_m_s,
            "ground_track_speed_m_s": self.ground_track_speed_m_s,
            "node": self.node.name,
        }


def _cross_time(t_before: float, t_after: float, el_min_deg: float,
                el_fn) -> float:
    """在 [t_before, t_after] 内线性插值求仰角穿越门限的时刻。"""
    e0 = float(el_fn(np.array([t_before]))[0]) - el_min_deg
    e1 = float(el_fn(np.array([t_after]))[0]) - el_min_deg
    denom = e1 - e0
    if abs(denom) < 1e-12:
        return t_after
    frac = -e0 / denom
    return t_before + frac * (t_after - t_before)


def load_orbit_and_node(cfg_path: str | Path
                        ) -> tuple[OrbitConfig, GroundNode, dict]:
    """从 ``params/constellation.yaml`` 一次性加载轨道、节点与接入参数。"""
    import yaml

    doc = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    return (OrbitConfig.from_yaml(cfg_path),
            GroundNode.from_yaml(cfg_path),
            doc)
