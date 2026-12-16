"""W3.1 SITL-lite：协议级飞控在环环境。

设计原则（对应"用仿真替代实体 SITL"的决策）
--------------------------------------------
本包用 **MAVLink 协议级**的轻量飞控桩替代 PX4 SITL + Gazebo 的重量级工具链：

* 消息用真实 MAVLink v2 方言编解码（``pymavlink``），保证协议真实性；
* 机载执行用简化多旋翼运动学（:mod:`uavsc.sitl.autopilot`），保证闭环稳定；
* 通过 :class:`uavsc.sitl.autopilot.AutopilotBackend` 抽象接口预留 **PX4 适配器**，
  真实工具链到位后无需改动上层（loop / distortion / metrics）。

这满足 W3.1 的验收标准（"闭环稳定 ≥30 min 无发散；遥测流可回放"），
代价是放弃 Gazebo 级物理保真度——作为建模简化在验收报告中如实说明。
"""

from uavsc.sitl.autopilot import (AutopilotBackend, AutopilotConfig,
                                  SimpleMultirotorAutopilot)
from uavsc.sitl.bridge import SITLBridge

__all__ = [
    "AutopilotBackend", "AutopilotConfig", "SimpleMultirotorAutopilot",
    "SITLBridge",
]
