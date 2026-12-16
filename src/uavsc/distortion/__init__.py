"""W3 失真注入器：比特级（3.3）与语义级（3.4）。

* :mod:`uavsc.distortion.bit_level` —— 丢帧 / 量化 / 时延三类**比特级**失真；
* :mod:`uavsc.distortion.semantic_level` —— 航点偏移 / 模式误切换 /
  意图优先级颠倒 / 监管字段丢失四类**语义级**失真（纪律三：不可省略）。

两者的区别是本质的：比特级失真的接收端"译码即知失真"，
语义级失真的接收端"译码成功但语义已错"——后者才是本课题度量创新的落点。
"""

from uavsc.distortion.bit_level import (BitDistortionConfig, BitLevelDistorter,
                                        LATENCY_MS_RANGE, LOSS_RANGE,
                                        QUANT_BITS_RANGE, field_bits,
                                        latlon_error_m, quantize_message,
                                        quantize_value, transport_latency_ms)
from uavsc.distortion.semantic_level import (SEMANTIC_TYPES,
                                             SemanticDistortionConfig,
                                             SemanticDistorter,
                                             SemanticJudgement)

__all__ = [
    "BitDistortionConfig", "BitLevelDistorter", "LOSS_RANGE",
    "QUANT_BITS_RANGE", "LATENCY_MS_RANGE", "field_bits", "quantize_value",
    "quantize_message", "transport_latency_ms", "latlon_error_m",
    "SemanticDistortionConfig", "SemanticDistorter", "SemanticJudgement",
    "SEMANTIC_TYPES",
]
