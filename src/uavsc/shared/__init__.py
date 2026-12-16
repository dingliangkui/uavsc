"""uavsc 部署命名空间：shared/（跨侧共享契约）。

机载端与地面侧都引用、且必须逐点一致的模块：
- 语义消息协议（messages / codec）
- 保障型分配问题形式化（约束 C1–C7、决策变量、evaluate）
- 语义失真—性能/合规损失映射系数与价值函数（distortion_map）

半实物验证中，这些契约以**同一份代码**部署到双侧，避免漂移。
"""

from __future__ import annotations

from uavsc.shared.codec import CodecConfig, MAVLinkCodec
from uavsc.shared.distortion_map import (DEFAULT_COEFFICIENTS, MapCoefficients,
                                         command_error, command_success,
                                         fit_coefficients, load_coefficients,
                                         regulatory_compliance)
from uavsc.shared.formulation import (CLASSES, ClassSpec, Decision, OptParams,
                                      SlotResult, constraint_table, evaluate,
                                      symbol_table, value_of, bits_of, cost_of,
                                      project_feasible)
from uavsc.shared.messages import (NUMERIC_SPECS, QUANT_SPAN,
                                   REGULATORY_REQUIRED_FIELDS, SemanticMessage)

__all__ = [
    "CodecConfig", "MAVLinkCodec",
    "DEFAULT_COEFFICIENTS", "MapCoefficients", "command_error",
    "command_success", "fit_coefficients", "load_coefficients",
    "regulatory_compliance",
    "CLASSES", "ClassSpec", "Decision", "OptParams", "SlotResult",
    "constraint_table", "evaluate", "symbol_table", "value_of", "bits_of",
    "cost_of", "project_feasible",
    "NUMERIC_SPECS", "QUANT_SPAN", "REGULATORY_REQUIRED_FIELDS",
    "SemanticMessage",
]
