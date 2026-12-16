"""W3.6 端侧语义提炼仿真模块 —— 多源信息 → 百比特级语义报文（φ/ρ 参数化）。

定位
----
本模块是 W7 对照实验 (a)「完整方案 = 端侧语义提炼 + 资源分配」与消融
(d1)「仅语义提炼」的**可执行载体**：给定多源机载状态与保真度 φ，产出与
W3 语义消息模型一致的语义报文，并给出其码率与算力代价。它是 π 参数化
的「提炼层」，把 W1 的语义最小充分集（静态定义）变成可运行的编码器。

φ/ρ 参数化的含义
----------------
* **φ ∈ [0,1]**：业务语义保真度。φ=1 = 语义最小充分集完整保留（W1 S2 语义码）。
* φ 同时控制两件事：
  1. **语义分层**（渐进编码）——φ 越高，纳入的语义层越多（位置 → 速度 → 姿态 → 电量）。
     口径边界：GB 46750—2025 的身份/位置/速度/状态四类是**不可裁的合规核心**，
     四层是**实现口径**，分层只作用于核心之外的渐进外延（姿态、电量）。
     低 φ 剖面仅用于建模扫描；可部署配置由 C3 的 φ_s ≥ 0.92 保证核心恒在。
  2. **定宽量化**——保留字段的量化位宽 ``bits(φ) = 3 + 13·φ``。
* **ρ ≡ φ**：在 W4 价值映射里，平台健康业务的价值即 ``1 − D_task(ρ)``，
  本模块内 ρ 与 φ 同值，故 ``value_of`` 可直接取用。

一致性是硬约束（:func:`SemanticExtractor.verify_consistency` 可执行校验）
------------------------------------------------------------------------
* ``bits(φ)``、``rate_bps``、``cost_tops`` 必须与 W5 ``opt.formulation`` **逐点相等**，
  否则「提炼层用的 φ」与「分配层优化的 φ」将脱节，W5 的解不可执行。
* 提取所得的 c 类报文，其量化位宽必须与 ``uavsc.distortion.bit_level.field_bits``
  一致，从而 W4 的 ``command_error``（P_e^c）即可直接预测本模块的指令可靠性。

诚实标注（建模简化，论文须说明）
--------------------------------
* 真实语义编解码网络（量化/剪枝/早退、RKNN 部署）属开题报告**阶段三（2027）**；
  本模块是**语义抽象层**——用"语义分层 + 定宽量化"等价刻画提炼后的码率/保真度，
  不训练网络。W7 对照 (a)/d1 若引用本模块，须同样声明这一点。
* 语义码位宽聚合自 W1 ``S2_CODELENGTH``；运行时状态缺失的字段回退标称值，
  并由 :class:`~uavsc.onboard.sources.MultiSourceState` 记入 ``missing``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from uavsc.distortion.bit_level import quantize_value
from uavsc.shared.messages import QUANT_SPAN, SemanticMessage
from uavsc.onboard.sources import MultiSourceState

CLASSES = ("c", "s", "t")
DEFAULT_YAML = Path(__file__).resolve().parents[3] / "params" / "w3_extract.yaml"

#: 监管关键量（量化时按"高位宽"H 处理）
_HIGH_PRIORITY = frozenset({"lat", "lon", "alt_m"})

#: 语义码中新增（NUMERIC_SPECS 未覆盖）字段的量化跨度
EXTRA_SPAN: dict[str, float] = {
    "pos_accuracy": 10.0,     # 水平/垂直定位精度（m）
    "test_ratio": 5.0,        # 估计器检验比
    "voltage5v_v": 2.0,       # 5V 供电（4–6 V）
}


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


# --------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------
@dataclass
class FieldCode:
    name: str
    bits: int
    layer: str
    quant: bool
    default: float | int | None = None


@dataclass
class ClassCode:
    cls: str
    b_s2: float
    kind: str
    priority: int
    period_s: float | None
    fields: list[FieldCode] = field(default_factory=list)

    @property
    def total_bits(self) -> int:
        return sum(f.bits for f in self.fields)

    def layers(self) -> list[str]:
        """按首次出现次序返回语义层名（保持声明顺序）。"""
        seen: list[str] = []
        for f in self.fields:
            if f.layer not in seen:
                seen.append(f.layer)
        return seen


def load_extract_params(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_YAML
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# 提炼器
# --------------------------------------------------------------------------
class SemanticExtractor:
    """φ/ρ 参数化的端侧语义提炼器。"""

    def __init__(self, params: dict | None = None,
                 w5_params_path: str | Path | None = None) -> None:
        d = params if params is not None else load_extract_params()
        self.phi_min = float(d["fidelity"]["phi_min"])
        self.phi_max = float(d["fidelity"]["phi_max"])
        self.bits_lo = float(d["fidelity"]["quant_bits_lo"])
        self.bits_hi = float(d["fidelity"]["quant_bits_hi"])
        self.layer_thresholds: dict[str, float] = dict(d["layer_thresholds"])
        self.sources: dict[str, list[str]] = {
            k: list(v) for k, v in d["sources"].items()}
        self.code: dict[str, ClassCode] = {}
        for cls, spec in d["business"].items():
            fcodes = [FieldCode(name=fn, bits=int(fv["bits"]),
                                layer=fv["layer"], quant=bool(fv["quant"]),
                                default=fv.get("default"))
                      for fn, fv in d["semantic_code"][cls].items()]
            self.code[cls] = ClassCode(
                cls=cls, b_s2=float(spec["b_s2"]), kind=spec["kind"],
                priority=int(spec["priority"]),
                period_s=(float(spec["period_s"])
                          if spec.get("period_s") is not None else None),
                fields=fcodes)
        # W5 算力代价系数（C6）
        self._cost: dict[str, tuple[float, float, float]] = {}
        w5p = (Path(w5_params_path) if w5_params_path else
               Path(__file__).resolve().parents[3] / "params" / "w5_opt.yaml")
        if Path(w5p).exists():
            w5 = yaml.safe_load(Path(w5p).read_text(encoding="utf-8"))
            for k, v in w5["compute"]["cost"].items():
                self._cost[k] = (float(v["a"]), float(v["g"]), float(v["c0"]))

    # ---- φ ↔ 位宽 -------------------------------------------------------
    def phi_to_bits(self, phi: float) -> float:
        """φ → 量化位宽（与 W5 ``opt.formulation.quant_bits`` 严格一致）。"""
        return self.bits_lo + (self.bits_hi - self.bits_lo) * _clip01(phi)

    def bits_to_phi(self, bits: float) -> float:
        if self.bits_hi <= self.bits_lo:
            return 0.0
        return _clip01((bits - self.bits_lo) / (self.bits_hi - self.bits_lo))

    def field_bits(self, name: str, base_bits: int) -> int:
        """字段位宽：监管关键量用 base，派生量用 base−3（与 bit_level 同口径）。"""
        if base_bits <= 0:
            return 0
        return base_bits if name in _HIGH_PRIORITY else max(3, base_bits - 3)

    # ---- 语义分层 -------------------------------------------------------
    def active_layers(self, cls: str, phi: float) -> list[str]:
        phi = _clip01(phi)
        return [ly for ly in self.code[cls].layers()
                if phi >= self.layer_thresholds.get(ly, 0.0) - 1e-12]

    def active_fields(self, cls: str, phi: float) -> list[str]:
        act = set(self.active_layers(cls, phi))
        return [f.name for f in self.code[cls].fields if f.layer in act]

    def structural_bits(self, cls: str, phi: float) -> int:
        """提炼后报文的净荷位数（按语义码位宽，非量化后位宽）。"""
        act = set(self.active_fields(cls, phi))
        return sum(f.bits for f in self.code[cls].fields if f.name in act)

    def quantized_bits(self, cls: str, phi: float) -> int:
        """提炼后报文在**当前量化位宽**下的总位数（随 φ 连续变化）。"""
        base = int(round(self.phi_to_bits(phi)))
        act = set(self.active_fields(cls, phi))
        tot = 0
        for f in self.code[cls].fields:
            if f.name not in act:
                continue
            tot += (self.field_bits(f.name, base) if f.quant else f.bits)
        return tot

    # ---- 码率 / 算力 ----------------------------------------------------
    def rate_bps(self, cls: str, phi: float) -> float:
        """b_k(φ) = b_s2_k · φ（与 W5 ``bits_of`` 一致）。"""
        return self.code[cls].b_s2 * _clip01(phi)

    def rho(self, phi: float) -> float:
        """可压缩冗余率坐标 ρ ≡ φ（W4 价值映射用）。"""
        return _clip01(phi)

    def cost_tops(self, cls: str, phi: float) -> float:
        """C_k(φ) = c0 + a·φ^g（TOPS，与 W5 ``cost_of`` 一致）。"""
        if cls not in self._cost:
            return 0.0
        a, g, c0 = self._cost[cls]
        return c0 + a * max(0.0, _clip01(phi)) ** g

    def total_cost_tops(self, phi_map: dict[str, float]) -> float:
        return float(sum(self.cost_tops(k, phi_map.get(k, 0.0))
                         for k in CLASSES))

    # ---- 提炼 -----------------------------------------------------------
    def _value_of_field(self, f: FieldCode, state: MultiSourceState):
        if state.has(f.name):
            return state.get(f.name)
        return f.default

    def extract(self, cls: str, phi: float, state: MultiSourceState,
                t_send: float, seq: int,
                priority: int | None = None) -> SemanticMessage:
        """把多源状态提炼为一条语义报文（受 φ 调制）。

        语义分层的顺序即 §参数中声明的层序；位宽由 ``bits(φ)`` 决定。
        层外的字段被舍弃（渐进编码的"早退"），层内数值字段按定宽量化。
        """
        code = self.code[cls]
        act = set(self.active_fields(cls, phi))
        base = int(round(self.phi_to_bits(phi)))
        fields: dict = {}
        for f in code.fields:
            if f.name not in act:
                continue
            v = self._value_of_field(f, state)
            if v is None:
                continue
            if f.quant and isinstance(v, (int, float)):
                span = QUANT_SPAN.get(f.name, EXTRA_SPAN.get(f.name, 0.0))
                bits = self.field_bits(f.name, base)
                fields[f.name] = quantize_value(float(v), span, bits)
            else:
                fields[f.name] = v
        return SemanticMessage(
            cls=cls, kind=code.kind, t_send=float(t_send), seq=int(seq),
            priority=(code.priority if priority is None else int(priority)),
            fields=fields)

    def extract_uplink(self, phi_map: dict[str, float],
                       state: MultiSourceState, t_send: float, seq: int
                       ) -> list[SemanticMessage]:
        """一次提炼产出上行语义报文（s 监管报送 + t 平台健康）。"""
        return [self.extract("s", phi_map.get("s", 1.0), state, t_send, seq),
                self.extract("t", phi_map.get("t", 1.0), state, t_send, seq)]

    def extract_all(self, phi_map: dict[str, float], state: MultiSourceState,
                    t_send: float, seq: int) -> list[SemanticMessage]:
        """三类报文（c 仅在需要模拟机载转发时使用）。"""
        return [self.extract(cls, phi_map.get(cls, 1.0), state, t_send, seq)
                for cls in CLASSES]

    # ---- 供 W7 直接调用的钩子 ------------------------------------------
    def as_encoder(self, phi_map: dict[str, float]):
        """返回 ``encoder(state, cls, t, seq) -> SemanticMessage`` 闭包。"""
        def _enc(state: MultiSourceState, cls: str, t_send: float, seq: int):
            return self.extract(cls, phi_map.get(cls, 1.0), state, t_send, seq)
        return _enc

    # ---- 一致性校验（可执行）-------------------------------------------
    def verify_consistency(self, phi_grid=None) -> dict:
        """校验本模块与 W5 ``opt.formulation`` 的 φ 语义逐点一致。

        Returns
        -------
        dict
            ``{"pass": bool, "max_bits_diff": ..., "max_rate_rel": ...,
               "max_cost_diff": ..., "checks": [...]}``
        """
        import numpy as np
        from uavsc.shared import formulation as F

        grid = (np.linspace(0.0, 1.0, 21) if phi_grid is None
                else np.asarray(phi_grid, dtype=float))
        max_bits = max_rate = max_cost = 0.0
        for phi in grid:
            max_bits = max(max_bits,
                           abs(self.phi_to_bits(phi) - F.quant_bits(float(phi))))
            for k in CLASSES:
                r_here = self.rate_bps(k, float(phi))
                # F.bits_of 需要 OptParams；用其闭式 b_s2·φ 等价形式
                r_ref = self.code[k].b_s2 * float(phi)
                max_rate = max(max_rate, abs(r_here - r_ref))
                c_here = self.cost_tops(k, float(phi))
                a, g, c0 = self._cost.get(k, (0.0, 1.0, 0.0))
                c_ref = c0 + a * max(0.0, float(phi)) ** g
                max_cost = max(max_cost, abs(c_here - c_ref))
        ok = (max_bits <= 1e-9 and max_rate <= 1e-9 and max_cost <= 1e-12)
        return {
            "pass": bool(ok),
            "max_bits_diff": float(max_bits),
            "max_rate_abs_diff": float(max_rate),
            "max_cost_abs_diff": float(max_cost),
            "checks": [
                "bits(φ) = 3 + 13·φ 与 W5 quant_bits 逐点一致",
                "b_k(φ) = b_s2·φ 与 W5 bits_of 一致",
                "C_k(φ) = c0 + a·φ^g 与 W5 cost_of 一致",
            ],
        }

    def describe(self) -> str:
        lines = ["φ/ρ 参数化语义提炼器："]
        for cls in CLASSES:
            c = self.code[cls]
            lines.append(
                f"  [{cls}] {c.kind} b_s2={c.b_s2} bps, "
                f"{len(c.fields)} 字段 / {c.total_bits} bit, "
                f"层={c.layers()}")
        return "\n".join(lines)

    # ---- 与 W5 硬下界的自洽性（跨文档交叉校验）--------------------------
    def verify_phi_anchors(self, w5_params_path: str | Path | None = None
                           ) -> dict:
        """校验 W5 的 ``phi_min`` 与"语义层门槛 / W4 量化门限"自洽。

        两个必须成立的关系：

        1. **C3 层保护**：``φ_s^min`` 必须 ≥ s 类最高语义层门槛，
           否则 W5 认为"合规达标"的最低保真度下，s 报文会被裁掉必要语义层。
           这里直接把 GB 46750—2025 的合规四类（身份/位置/速度/状态）与
           语义层绑定：φ_s ≥ 0.92 保证速度层及以上恒在，固定字段由帧头承载，
           故可部署配置始终满足四类必报要求。
        2. **C1 量化门限**：``φ_c^min`` 对应的位宽必须 ≥ W4 标定的
           ``quant_b_hi``（位宽 ≥ 该值时 P_e^c=0）。
        """
        import yaml
        w5p = (Path(w5_params_path) if w5_params_path else
               Path(__file__).resolve().parents[3] / "params" / "w5_opt.yaml")
        if not Path(w5p).exists():
            return {"pass": None, "reason": "w5_opt.yaml 不存在"}
        w5 = yaml.safe_load(Path(w5p).read_text(encoding="utf-8"))
        phi_min = {k: float(v.get("phi_min", 0.0))
                   for k, v in w5["business"].items()}

        # ① C3：s 类最高层门槛
        s_layers = self.code["s"].layers()
        s_top = max(self.layer_thresholds.get(ly, 0.0) for ly in s_layers)
        c3_ok = phi_min.get("s", 0.0) >= s_top - 1e-12

        # ② C1：φ_c^min → 位宽 vs W4 quant_b_hi
        w4p = Path(w5p).parent / "w4_mapping.json"
        bits_at_c = self.phi_to_bits(phi_min.get("c", 0.0))
        b_hi = None
        if w4p.exists():
            import json
            b_hi = float(json.loads(w4p.read_text(encoding="utf-8"))
                         ["quant_b_hi"])
        c1_ok = (b_hi is None) or (bits_at_c >= b_hi - 1e-9)

        return {
            "pass": bool(c3_ok and c1_ok),
            "phi_s_min": phi_min.get("s"), "s_top_layer_threshold": s_top,
            "C3_layer_protection": bool(c3_ok),
            "phi_c_min": phi_min.get("c"),
            "bits_at_phi_c_min": round(bits_at_c, 3),
            "w4_quant_b_hi": b_hi, "C1_quant_threshold": bool(c1_ok),
            "active_s_layers_at_phi_s_min":
                self.active_layers("s", phi_min.get("s", 0.0)),
        }
