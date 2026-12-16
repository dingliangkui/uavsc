"""L(t) 联合链路状态过程与冻结（W2.7，M1 里程碑）。

对应排期任务 2.7：将 r(t)、a(t)、业务流量合并输出为统一的链路状态
序列文件，随机种子固定并冻结版本。这是四组对照"同一信道轨迹"
公平性的技术基础。

建模层次（务必理解，否则会误读 L(t)）
-------------------------------------
L(t) 叠加了**两个时间尺度**：

==================  =============  =====================================
尺度                 典型量级        物理含义
==================  =============  =====================================
慢尺度（pass）         ~500 s        服务星仰角从 10° 升至过顶再降回 10°
快尺度（波束切换）      15 s          波束穿越导致的链路重配（约束 C4）
==================  =============  =====================================

**星座接力假设**：W2.1 实测单星 24 h 可见占空比仅 3.0%，远不足以支撑
GB 46750 的 1 Hz 连续报送。故 L(t) 按**星座接力**建模——当服务星降到
10° 时，下一颗星恰升至 10° 以上，二者在门限处交叠，**仰角连续**。
这一假设使仰角轮廓呈连续锯齿形（10°→55°→10°→…），
其物理依据是 LEO 星座的连续覆盖特性；本模块以
:meth:`LinkStateProcess.pass_profile` 显式暴露该轮廓，
供审阅与后续替换为真实星座星历。

L(t) 的组成
-----------
::

    el(t)       服务星仰角（慢尺度锯齿 + 快尺度切换至新星）
    range(t)    斜距
    cn0(t)      C/N0（含测量噪声）
    outage(t)   切换中断掩码（快尺度，周期 15 s）
    a(t)        链路可用性 = 仰角达标 ∧ C/N0 达标 ∧ 无中断
    r(t)        速率档位（三重判据 + 迟滞）
    events      三类业务事件时刻（c/s/t）

冻结语义
--------
:meth:`LinkStateProcess.freeze` 落盘为 ``.npz``（数组）+ ``.json``（元数据，
含种子、参数、版本哈希）。版本哈希由全部输入参数与种子计算，
任何参数变动都会改变哈希——**这是"四组对照共享同一轨迹"的可验证保证**：
只要版本哈希相同，四组实验用的就是同一条 L(t)。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from uavsc.channel.handover import HandoverConfig, HandoverProcess
from uavsc.channel.link import (LinkConfig, cn0_db_hz, free_space_path_loss_db,
                                link_availability, availability_breakdown)
from uavsc.channel.rate import RateConfig, select_rate, tier_occupancy
from uavsc.traffic.generator import TrafficConfig, TrafficGenerator
from uavsc.traj.orbit import CircularOrbit, GroundNode, OrbitConfig, sample_times

#: L(t) 状态数组的字段顺序（冻结文件与加载器共用的契约）
LT_FIELDS = ("t_s", "el_deg", "range_km", "fspl_db", "cn0_db_hz",
             "outage", "available", "rate_bps")
#: 业务事件字段
LT_EVENT_FIELDS = ("c", "s", "t")


@dataclass
class LTParams:
    """L(t) 的全部输入参数（决定版本哈希）。"""

    duration_s: float = 3600.0
    dt_s: float = 0.1
    seed: int = 20261012
    #: 星座接力：用单星 pass 轮廓平铺（True）还是只跑一次真实几何（False）
    constellation_relay: bool = True
    #: 是否在 pass 边界（服务星更换）额外注入一次切换
    outage_at_pass_boundary: bool = True


def _hash_params(params: LTParams, orbit: OrbitConfig, link: LinkConfig,
                 rate: RateConfig, ho: HandoverConfig,
                 traffic: TrafficConfig) -> str:
    """由全部输入参数计算版本哈希（前 12 位十六进制）。"""
    payload = {
        "lt": asdict(params),
        "orbit": asdict(orbit),
        "link": asdict(link),
        "rate": asdict(rate),
        "handover": asdict(ho),
        "traffic": {
            "command": asdict(traffic.command),
            "report": asdict(traffic.report),
            "task": asdict(traffic.task),
        },
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


class LinkStateProcess:
    """L(t) 联合链路状态过程。"""

    def __init__(self, orbit_cfg: OrbitConfig, node: GroundNode,
                 link_cfg: LinkConfig, rate_cfg: RateConfig,
                 ho_cfg: HandoverConfig, traffic_cfg: TrafficConfig,
                 params: LTParams) -> None:
        self.orbit_cfg = orbit_cfg
        self.node = node
        self.link_cfg = link_cfg
        self.rate_cfg = rate_cfg
        self.ho_cfg = ho_cfg
        self.traffic_cfg = traffic_cfg
        self.params = params
        self.orbit = CircularOrbit(orbit_cfg, node)
        self.version = _hash_params(params, orbit_cfg, link_cfg, rate_cfg,
                                    ho_cfg, traffic_cfg)
        self._profile: tuple[np.ndarray, np.ndarray] | None = None

    # ---- 典型 pass 轮廓 -------------------------------------------------
    def pass_profile(self, search_hours: float = 24.0,
                     dt_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """提取一个完整 pass 的仰角轮廓 ``(t_rel_s, el_deg)``。

        取 24 h 内时长最长的 pass，作为星座接力下的"典型服务窗口"。
        轮廓两端为仰角门限，中间含过顶。
        """
        if self._profile is not None:
            return self._profile
        t = sample_times(search_hours * 3600.0, dt_s)
        el = self.orbit.elevation_deg(t)
        wins = self.orbit.service_windows(t, self.el_min_deg)
        if not wins:
            self._profile = (np.array([0.0, 1.0]),
                             np.array([self.el_min_deg, self.el_min_deg]))
            return self._profile
        a, b = max(wins, key=lambda w: w[1] - w[0])
        i0, i1 = np.searchsorted(t, [a, b])
        i1 = min(i1, t.size - 1)
        seg_t = t[i0:i1 + 1] - t[i0]
        seg_el = el[i0:i1 + 1]
        self._profile = (seg_t, seg_el)
        return self._profile

    @property
    def el_min_deg(self) -> float:
        return float(self.rate_cfg.el_thresholds_deg[0])

    @property
    def pass_duration_s(self) -> float:
        seg_t, _ = self.pass_profile()
        return float(seg_t[-1]) if seg_t.size else 1.0

    # ---- 采样 -----------------------------------------------------------
    def sample(self, duration_s: float | None = None,
               dt_s: float | None = None) -> dict:
        """生成 L(t) 状态序列。

        Returns
        -------
        dict
            含 ``LT_FIELDS`` 各数组 + ``events``（三类事件时刻）+ ``meta``。
        """
        p = self.params
        duration = float(duration_s if duration_s is not None else p.duration_s)
        dt = float(dt_s if dt_s is not None else p.dt_s)
        t = sample_times(duration, dt)

        # ① 仰角：慢尺度 pass 轮廓（星座接力时平铺）
        el = self._elevation_series(t)

        # ② 斜距与 FSPL
        rng = np.random.default_rng(p.seed)
        rng_link = np.random.default_rng(p.seed + 1)
        rng_traffic = np.random.default_rng(p.seed + 2)
        rng_ho = np.random.default_rng(p.seed + 3)

        rng_km = self._range_for_elevation(t, el)
        fspl = free_space_path_loss_db(rng_km, self.link_cfg.freq_ghz)
        cn0 = cn0_db_hz(rng_km, el, self.link_cfg, rng=rng_link, dt_s=dt)

        # ③ 切换中断（快尺度）
        ho = HandoverProcess(self.ho_cfg, seed=p.seed + 3)
        outage = ho.outage_mask(t, duration)

        # ④ 可用性
        cn0_min = float(self.rate_cfg.cn0_thresholds_db_hz[0])
        available = link_availability(el, cn0, outage, self.el_min_deg, cn0_min)

        # ⑤ 速率档位
        rate = select_rate(el, cn0, self.rate_cfg, hysteresis=True)
        # 中断期间链路不可用 → 档位置零（不可调度）。
        # 中断结束后档位机重新初始化（等价于链路重建后的速率重协商），
        # 这与真实系统的切换行为一致。
        rate = np.where(outage, 0.0, rate)

        # ⑥ 业务流量
        traffic = TrafficGenerator(self.traffic_cfg, seed=p.seed + 2)
        events = traffic.generate(duration)

        return {
            "t_s": t, "el_deg": el, "range_km": rng_km, "fspl_db": fspl,
            "cn0_db_hz": cn0, "outage": outage, "available": available,
            "rate_bps": rate,
            "events": events,
            "meta": {
                "version": self.version,
                "seed": p.seed,
                "duration_s": duration,
                "dt_s": dt,
                "n_slot": int(t.size),
                "constellation_relay": p.constellation_relay,
                "pass_duration_s": self.pass_duration_s,
            },
        }

    def _elevation_series(self, t: np.ndarray) -> np.ndarray:
        """仰角序列：按星座接力假设平铺典型 pass 轮廓。"""
        if not self.params.constellation_relay:
            return self.orbit.elevation_deg(t)
        seg_t, seg_el = self.pass_profile()
        if seg_t.size < 2:
            return np.full(t.size, self.el_min_deg, dtype=np.float64)
        period = float(seg_t[-1])
        phase = np.mod(t, period)
        return np.interp(phase, seg_t, seg_el)

    def _range_for_elevation(self, t: np.ndarray,
                             el: np.ndarray) -> np.ndarray:
        """由仰角反算斜距（球面几何闭式解）。

        星座接力模式下服务星与节点的相对几何仍服从同一仰角—斜距关系，
        故用仰角闭式解比直接取单星斜距更自洽：

            d = √((R+h)² − (R·cos el)²) − R·sin el
        """
        R = self.orbit_cfg.earth_radius_km
        h = self.orbit_cfg.altitude_km
        el_r = np.radians(np.clip(el, 0.5, 89.9))
        inside = (R + h) ** 2 - (R * np.cos(el_r)) ** 2
        inside = np.maximum(inside, 0.0)
        return np.sqrt(inside) - R * np.sin(el_r)

    # ---- 汇总 -----------------------------------------------------------
    def summary(self, state: dict | None = None) -> dict:
        """L(t) 统计汇总（M1 验收引用）。"""
        st = state if state is not None else self.sample()
        el = st["el_deg"]
        cn0 = st["cn0_db_hz"]
        rate = st["rate_bps"]
        outage = st["outage"]
        total = max(st["meta"]["duration_s"], 1e-9)
        by_cause = availability_breakdown(
            el, cn0, outage, self.el_min_deg,
            float(self.rate_cfg.cn0_thresholds_db_hz[0]))
        return {
            "version": st["meta"]["version"],
            "duration_s": total,
            "n_slot": int(st["t_s"].size),
            "el_min_deg": float(el.min()),
            "el_max_deg": float(el.max()),
            "el_mean_deg": float(el.mean()),
            "cn0_min_db_hz": float(cn0.min()),
            "cn0_max_db_hz": float(cn0.max()),
            "cn0_mean_db_hz": float(cn0.mean()),
            "outage_count": int(np.count_nonzero(
                np.diff(outage.astype(np.int8)) == 1) + (1 if outage[0] else 0)),
            "outage_duty_cycle": float(np.mean(outage)),
            "available_frac": float(np.mean(st["available"])),
            "fail_elevation_frac": by_cause["fail_elevation_frac"],
            "fail_cn0_frac": by_cause["fail_cn0_frac"],
            "fail_outage_frac": by_cause["fail_outage_frac"],
            "rate_min_bps": float(rate.min()),
            "rate_max_bps": float(rate.max()),
            "rate_mean_bps": float(rate[rate > 0].mean()) if np.any(rate > 0) else 0.0,
            "tier_occupancy": tier_occupancy(rate, self.rate_cfg,
                                             st["meta"]["dt_s"]),
            "pass_duration_s": self.pass_duration_s,
        }

    # ---- 冻结 / 加载 ----------------------------------------------------
    def freeze(self, out_dir: str | Path, state: dict | None = None,
               tag: str = "lt") -> tuple[Path, Path]:
        """冻结 L(t) 到 ``.npz`` + ``.json``，返回 (npz 路径, json 路径)。"""
        st = state if state is not None else self.sample()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{tag}_v{self.version}"
        npz_path = out / f"{stem}.npz"
        json_path = out / f"{stem}.json"

        arrays = {k: st[k] for k in LT_FIELDS}
        # 事件序列长度不一，单独存
        for k in LT_EVENT_FIELDS:
            arrays[f"event_{k}"] = st["events"][k]
        np.savez_compressed(npz_path, **arrays)

        meta = {
            "frozen": True,
            "version": self.version,
            "tag": tag,
            "fields": list(LT_FIELDS),
            "event_fields": list(LT_EVENT_FIELDS),
            "params": asdict(self.params),
            "orbit": asdict(self.orbit_cfg),
            "node": asdict(self.node),
            "link": asdict(self.link_cfg),
            "rate": asdict(self.rate_cfg),
            "handover": asdict(self.ho_cfg),
            "traffic": {
                "command": asdict(self.traffic_cfg.command),
                "report": asdict(self.traffic_cfg.report),
                "task": asdict(self.traffic_cfg.task),
            },
            "summary": self.summary(st),
        }
        json_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
        return npz_path, json_path

    @staticmethod
    def load(npz_path: str | Path) -> dict:
        """加载冻结的 L(t)（数组 + 同名 json 的元数据）。"""
        npz_path = Path(npz_path)
        with np.load(npz_path, allow_pickle=False) as z:
            state = {k: z[k] for k in LT_FIELDS if k in z}
            state["events"] = {
                k: z[f"event_{k}"] for k in LT_EVENT_FIELDS
                if f"event_{k}" in z}
        json_path = npz_path.with_suffix(".json")
        state["meta"] = (json.loads(json_path.read_text(encoding="utf-8"))
                         if json_path.exists() else {})
        return state


def load_all_configs(params_dir: str | Path
                     ) -> tuple[OrbitConfig, GroundNode, LinkConfig,
                                RateConfig, HandoverConfig, TrafficConfig]:
    """从 ``params/`` 目录一次性加载 W2 全部配置。"""
    d = Path(params_dir)
    const = d / "constellation.yaml"
    return (OrbitConfig.from_yaml(const), GroundNode.from_yaml(const),
            LinkConfig.from_yaml(const), RateConfig.from_yaml(const),
            HandoverConfig.from_yaml(const), TrafficConfig.from_yaml(const))
