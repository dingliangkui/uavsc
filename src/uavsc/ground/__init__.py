"""uavsc 部署命名空间：ground/（地面侧）。

地面站 / 离线求解 / 仿真支撑 / 实验分析模块的统一定位。
半实物验证中，本命名空间内的模块**不上机**，运行于地面站或离线环境。

注意：本命名空间内的部分模块（如 drl 基线）反向依赖 onboard/ 的在线
分配器作对比，故 __init__ 不做全量聚合导出，避免循环导入；
各模块请按需直接 import 其子模块路径。
"""

from __future__ import annotations

# 仅聚合导出无反向依赖的模块（避免 ground.drl -> onboard.allocator 循环）
from uavsc.shared.distortion_map import (DEFAULT_COEFFICIENTS,
                                         MapCoefficients, command_error)
from uavsc.ground.empirical_map import EmpiricalMap, load_empirical_map
from uavsc.ground.gnss_coupling import GnssCoupling, coupling_table
from uavsc.ground.hierarchical import (HierarchicalSolver, joint_solve,
                                       hierarchical_solve)
from uavsc.ground.library import (ConfigLibrary, build_library,
                                  queue_level_of)
from uavsc.ground.semantic_profile import (PHASES, SemanticProfileTable,
                                           build_semantic_profiles,
                                           load_w46_conditional_fields)

__all__ = [
    "MapCoefficients", "DEFAULT_COEFFICIENTS", "command_error",
    "EmpiricalMap", "load_empirical_map",
    "GnssCoupling", "coupling_table",
    "HierarchicalSolver", "joint_solve", "hierarchical_solve",
    "ConfigLibrary", "build_library", "queue_level_of",
    "PHASES", "SemanticProfileTable", "build_semantic_profiles",
    "load_w46_conditional_fields",
]
