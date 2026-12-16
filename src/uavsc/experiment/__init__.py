"""W7 四组对照实验（M3 可证伪检验）。

模块
----
compliance   W7.8 中断期合规口径判定（严格 / 宽松两口径）
caliber      W1 三口径码率（S0 / S1 / S2）的单一数据源与校验
fair         W7.1 对照公平性配置与自检（机制变量正交）
arms         W7.2–7.5 四组方案统一运行器 → 结果集 A/B/C/D
contrib      W7.6 贡献度分离与显著性检验
boundary     W7.7 性能边界曲线与可行率速率下界
"""

from uavsc.experiment.caliber import CALIBERS, CaliberSpec, caliber_rates
from uavsc.experiment.compliance import (COMPLIANCE_CALIBERS,
                                         compliance_two_calibers,
                                         match_due_to_sent)

__all__ = ["CALIBERS", "CaliberSpec", "caliber_rates",
           "COMPLIANCE_CALIBERS", "compliance_two_calibers",
           "match_due_to_sent"]
