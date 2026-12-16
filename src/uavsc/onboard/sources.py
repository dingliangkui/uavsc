"""W3.6 多源状态容器 —— 端侧语义提炼的输入面。

按开题报告研究内容二，端侧语义提炼把**三类来源**融合为一条语义报文：

====================  ==================================================
来源                   内容
====================  ==================================================
``nav_solution``      导航解算量（经纬高、速度、姿态）——位置与姿态语义
``flight_control``    飞控状态量（估计器置信度、传感器/供电健康、链路、起降）
``payload``           载荷感知结果（目标/跟踪等；公开日志无载荷 topic，预留）
====================  ==================================================

字段按来源分组的**优先级**解析：``payload`` > ``flight_control`` > ``nav_solution``
（更靠近"任务语义"的来源优先覆盖同名字段）。未提供的字段在提炼时回退到
语义码声明的标称值，且如实记入 :attr:`MultiSourceState.missing`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: 来源解析优先级（越靠前越优先）
SOURCE_PRIORITY = ("payload", "flight_control", "nav_solution")


@dataclass
class MultiSourceState:
    """一个提炼时刻的多源状态快照。"""

    t_s: float = 0.0
    payload: dict = field(default_factory=dict)
    flight_control: dict = field(default_factory=dict)
    nav_solution: dict = field(default_factory=dict)

    def get(self, name: str, default=None):
        """按优先级解析字段值。"""
        for src in SOURCE_PRIORITY:
            d = getattr(self, src)
            if name in d and d[name] is not None:
                return d[name]
        return default

    def has(self, name: str) -> bool:
        return any(name in getattr(self, s) for s in SOURCE_PRIORITY)

    def resolve(self, names, defaults: dict | None = None
                ) -> tuple[dict, list[str]]:
        """批量解析字段 → ``(值字典, 缺失字段列表)``。

        缺失字段按 ``defaults`` 回退；``defaults`` 未给出的缺失字段不进结果。
        """
        defaults = defaults or {}
        values: dict = {}
        missing: list[str] = []
        for n in names:
            v = self.get(n)
            if v is None:
                missing.append(n)
                if n in defaults:
                    values[n] = defaults[n]
            else:
                values[n] = v
        return values, missing

    # ---- 构造器 ---------------------------------------------------------
    @classmethod
    def from_autopilot(cls, state: dict, t_s: float | None = None
                       ) -> "MultiSourceState":
        """从 SITL 机载状态构造（W3.1 ``AutopilotBackend.state`` 的适配）。"""
        fc_keys = ("estimator_conf", "sensor_ok", "power_ok", "link_status",
                   "landed", "mode", "armed", "battery_pct")
        nav_keys = ("lat", "lon", "alt_m", "fix_type", "v_n", "v_e", "v_d",
                    "roll", "pitch", "yaw")
        fc = {k: state[k] for k in fc_keys if k in state}
        nav = {k: state[k] for k in nav_keys if k in state}
        return cls(t_s=float(state.get("t", 0.0)) if t_s is None else t_s,
                   flight_control=fc, nav_solution=nav)

    def as_dict(self) -> dict:
        """平铺为单层字典（便于落盘与调试）。"""
        out: dict = {}
        for src in reversed(SOURCE_PRIORITY):    # 低优先级先写，高优先级覆盖
            out.update(getattr(self, src))
        return out
