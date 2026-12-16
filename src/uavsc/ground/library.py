"""W5.6 语义配置库构造（离线）。

配置空间（覆盖 W2 生成的全部典型工况）
--------------------------------------
::

    r(t)   ∈ {400, 600, 1200, 2400} bps          （W2 四档）
    a(t)   ∈ {0, 1}                              （W2 可用性）
    queue  ∈ {0,1,2,3}                           （积压四分位）
    C_npu  ∈ {1.0, 1.5, 2.0} TOPS                （C6 三档）

共 4×2×4×3 = 96 个配置；每个配置离线求一次最优保真度 φ*，写入库。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from uavsc.shared.formulation import CLASSES, OptParams

__all__ = [
    "ConfigLibrary",
    "Q_LEVELS",
    "R_TIERS",
    "TOPS_TIERS",
    "build_library",
    "queue_level_of",
]

R_TIERS = (400.0, 600.0, 1200.0, 2400.0)
Q_LEVELS = 4
TOPS_TIERS = (1.0, 1.5, 2.0)


def queue_level_of(total_queue_bits: float, queue_ref_bits: float) -> int:
    """把队列积压离散到 4 档（0=空 … 3=满）。"""
    if total_queue_bits <= 0:
        return 0
    frac = min(1.0, total_queue_bits / max(queue_ref_bits, 1e-9))
    return min(Q_LEVELS - 1, int(frac * Q_LEVELS))


@dataclass
class ConfigLibrary:
    """离线配置库（(r, a, queue, tops) → φ*）。"""

    table: dict[tuple, dict] = field(default_factory=dict)
    queue_ref_bits: float = 2000.0

    def key(self, r_bps: float, available: bool, q_level: int,
            tops: float) -> tuple:
        r = min(R_TIERS, key=lambda x: abs(x - r_bps))
        t = min(TOPS_TIERS, key=lambda x: abs(x - tops))
        return (r, bool(available), int(q_level), t)

    def get(self, r_bps: float, available: bool, total_queue_bits: float,
            tops: float) -> dict:
        q = queue_level_of(total_queue_bits, self.queue_ref_bits)
        return self.table[self.key(r_bps, available, q, tops)]

    def coverage(self) -> dict:
        return {"n_configs": len(self.table),
                "r_tiers": list(R_TIERS), "q_levels": Q_LEVELS,
                "tops_tiers": list(TOPS_TIERS)}

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        obj = {",".join(map(str, k)): v for k, v in self.table.items()}
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "ConfigLibrary":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        table = {}
        for k, v in raw.items():
            parts = k.split(",")
            key = (float(parts[0]), parts[1] == "True", int(parts[2]),
                   float(parts[3]))
            table[key] = v
        return cls(table=table)


def build_library(params: OptParams, seed: int = 0) -> ConfigLibrary:
    """离线构建配置库（覆盖 W2 四档 × 可用性 × 队列 × 算力）。"""
    # 延迟导入：避免 ground.library ↔ onboard.allocator 的模块级循环依赖
    from uavsc.onboard.allocator import LyapunovAllocator, LyapunovConfig

    lib = ConfigLibrary(queue_ref_bits=params.slot_s * 2000.0)
    for r in R_TIERS:
        for a in (True, False):
            for ql in range(Q_LEVELS):
                for tops in TOPS_TIERS:
                    alloc = LyapunovAllocator(params, LyapunovConfig(
                        V=6.0, slot_s=params.slot_s))
                    # 代表性队列：s 类积压随 ql 增大
                    qref = params.slot_s * 2000.0
                    alloc.Q = {k: qref * (ql / Q_LEVELS) for k in CLASSES}
                    st = alloc.step({k: 0.0 for k in CLASSES}, r, a, tops)
                    lib.table[lib.key(r, a, ql, tops)] = {
                        "phi": st["decision"].phi,
                        "objective": st["objective"],
                        "feasible": st["feasible"],
                    }
    return lib
