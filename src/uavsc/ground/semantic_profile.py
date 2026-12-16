"""W5.6 语义配置库的**阶段参数化**扩展（W4.6 结论落地）。

为什么需要本模块
----------------
W5.6 原设计是"离线构造**固定**配置库 + 运行时查表"，其前提是**语义最小充分集
S\\* 跨场景稳定**（假设 H2）。W4.6 用全量 10 份日志实测给出**分层结论**：

* **Φ-必要口径（R）成立**（共同覆盖/飞行阶段下 Jaccard = 1.000）
  → 存在跨场景不变的**稳定核心 S\\*_core**（监管必需字段），**固定配置库可行**；
* **经验可压缩口径（E）不成立**（最佳 0.889）
  → 提炼后**可省字段集**随活动度/飞行阶段变化，且 13 个不稳定字段
    **可由飞行阶段完全解释**（起降标志、指令 param4–7、链路统计、武装状态）。

因此正确形态是：**固定核心 + 飞行阶段参数化外延**，而非单一固定表。
本模块把该结论落成可执行结构：

::

    S*(phase) = S*_core ∪ S*_cond(phase)

* ``S*_core``：全体阶段共有的字段（Φ-必要，H2-R 成立的部分）；
* ``S*_cond(phase)``：该阶段额外纳入的条件字段（按阶段查表）。

与 W5.6 的资源分配配置库（``library.py``：``(r,a,queue,tops) → φ*``）**正交**：
本模块管"**提炼哪些字段**"，``library.py`` 管"**给多少保真度**"。两者组合即
"提炼层 + 分配层"的完整配置。
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "PHASES",
    "SemanticProfileTable",
    "build_semantic_profiles",
    "load_phi_required",
    "load_w46_conditional_fields",
]

#: 飞行阶段编码 → 名称（与 W4.6 脚本一致）
PHASES: dict[int, str] = {0: "地面", 1: "爬升", 2: "下降", 3: "巡航/悬停"}

#: 目录基准
_ROOT = Path(__file__).resolve().parents[3]


def load_w46_conditional_fields(path: str | Path | None = None) -> list[dict]:
    """读取 W4.6 产出的条件外延表（``w46_conditional_fields.csv``）。"""
    p = (Path(path) if path else _ROOT / "result" / "tables" /
         "w46_conditional_fields.csv")
    if not Path(p).exists():
        return []
    rows: list[dict] = []
    with open(p, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "field": r["字段"],
                "category": r["语义类别"],
                "in_scenes": [x for x in r["纳入场景"].split("、") if x],
                "out_scenes": [x for x in r["缺席场景"].split("、") if x],
            })
    return rows


def load_phi_required(path: str | Path | None = None) -> set[str]:
    """Φ 必需字段全集（``topic:field``），来自 W1.4 交付物。"""
    p = (Path(path) if path else _ROOT / "params" /
         "semantic_min_sufficient_set.json")
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    out: set[str] = set()
    for v in d["classes"].values():
        for t in v["topics"]:
            for f in t["required_fields"]:
                out.add(f"{t['topic']}:{f}")
    return out


@dataclass
class SemanticProfileTable:
    """固定核心 + 阶段外延的语义配置表。"""

    core: set[str] = field(default_factory=set)
    conditional: dict[str, set[str]] = field(default_factory=dict)
    comments: dict = field(default_factory=dict)

    def fields_for(self, phase: str) -> set[str]:
        """该阶段应提炼的字段集 ``S*_core ∪ S*_cond(phase)``。"""
        return set(self.core) | set(self.conditional.get(phase, set()))

    def fields_for_code(self, code: int) -> set[str]:
        return self.fields_for(PHASES.get(int(code), str(code)))

    def phases(self) -> list[str]:
        return sorted(self.conditional)

    def coverage(self) -> dict:
        per_phase = {p: len(self.fields_for(p)) for p in self.phases()}
        return {"core_size": len(self.core), "n_phases": len(self.conditional),
                "per_phase_size": per_phase,
                "extension_size": {p: len(self.conditional.get(p, set()))
                                   for p in self.phases()}}

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "core": sorted(self.core),
            "conditional": {k: sorted(v) for k, v in self.conditional.items()},
            "comments": self.comments,
        }
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "SemanticProfileTable":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(core=set(d["core"]),
                   conditional={k: set(v)
                                for k, v in d.get("conditional", {}).items()},
                   comments=d.get("comments", {}))


def build_semantic_profiles(
        phi_required: set[str] | None = None,
        conditional_rows: list[dict] | None = None,
        phases: "list[str] | None" = None) -> SemanticProfileTable:
    """由 W4.6 结果构建"固定核心 + 阶段外延"表。

    构造规则（严格对应 H2 的分层结论）：

    1. 候选全集 ``U = Φ 必需字段``（H2-R 已证跨场景不变 → 固定核心的**上界**）；
    2. 某字段若在**任一**阶段缺席，即判为**条件字段**，其"纳入阶段"取自
       W4.6 实测（按阶段池化的非退化观测）；
    3. 其余字段进入**稳定核心 S*_core**。
    """
    phases = phases or [PHASES[c] for c in sorted(PHASES)]
    rows = (conditional_rows if conditional_rows is not None
            else load_w46_conditional_fields())
    U = phi_required if phi_required is not None else load_phi_required()

    conditional: dict[str, set[str]] = {p: set() for p in phases}
    cond_fields: set[str] = set()
    for r in rows:
        f = r["field"]
        if f not in U:
            continue
        cond_fields.add(f)
        for sc in r["in_scenes"]:
            if sc in conditional:
                conditional[sc].add(f)
    core = set(U) - cond_fields
    return SemanticProfileTable(
        core=core, conditional=conditional,
        comments={
            "source": "W4.6 假设检验（docs/W4.6_假设检验报告.md）",
            "rationale": ("H2-Φ必要口径成立 → 稳定核心可固定；"
                          "H2-经验可压缩口径不成立 → 条件外延按飞行阶段参数化"),
            "note": ("核心字段取自 Φ 必需集并剔除任何在部分阶段缺席的条件字段；"
                     "条件字段的'纳入阶段'来自实测（阶段池化的非退化观测）"),
        })
