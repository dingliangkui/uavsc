"""uavsc 部署命名空间：onboard/（机载端，通导算终端）。

机载通导算终端上运行的模块，半实物验证中部署到 RK3588 等边缘终端：
- 端侧语义提炼（extractor / sources）
- Lyapunov 在线分配（allocator）
- 中断三层响应（recovery）
- 配置查表运行时（policy_runtime）
- 算力代价模型（cost_model）
- 业务价值查表（value_runtime）

共同特征：运行时输入均为机载本地可得量（当前时隙容量、可用性、队列、
机载状态），不依赖未来链路状态或离线训练。
"""

from __future__ import annotations

from uavsc.onboard.allocator import (LyapunovAllocator, LyapunovConfig,
                                     make_arrivals, run_lyapunov)
from uavsc.onboard.cost_model import ComputeCostModel
from uavsc.onboard.extractor import (CLASSES, EXTRA_SPAN, ClassCode,
                                     FieldCode, SemanticExtractor,
                                     load_extract_params)
from uavsc.onboard.policy_runtime import RuntimePolicy
from uavsc.onboard.recovery import (RecoveryConfig, RecoveryLayer,
                                    run_with_recovery)
from uavsc.onboard.sources import MultiSourceState
from uavsc.onboard.value_runtime import BusinessValueScale, WeightConfig

__all__ = [
    "SemanticExtractor", "MultiSourceState", "ClassCode", "FieldCode",
    "load_extract_params", "EXTRA_SPAN", "CLASSES",
    "LyapunovAllocator", "LyapunovConfig", "make_arrivals", "run_lyapunov",
    "RecoveryConfig", "RecoveryLayer", "run_with_recovery",
    "RuntimePolicy",
    "ComputeCostModel",
    "BusinessValueScale", "WeightConfig",
]
