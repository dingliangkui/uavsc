"""W7.8 中断期合规口径判定（监管报送）。

要回答的问题
------------
中断期链路不可用，s 类监管报送无法按时发出。三层响应（5.5）的做法是
**中断期按语义切片降采样、恢复后限时补报**。那么，这种处置能否计为"达标"？

两种口径
--------
**宽松（工程口径）**
    数据最终可用即可。中断期丢弃的报送只要在 ``backfill_deadline_s`` 内
    补齐，即计达标。理由：监管方关心"该报的数据是否报到了"，允许短时补报。

**严格（规范口径）**
    GB 46750—2025 要求报送间隔 ≤ ``reg_interval_max_s``（1 s）。
    时间戳间隔**已经发生**超限，事后补报属于新的一次报送，
    **不能回溯消除已发生的时间缺口**。理由：监管判据建立在时间序列上，
    间隔缺口本身就是判据的一部分（例如航迹重建的插值误差）。

结论（本模块量化）
------------------
两口径的达标率之差，恰为"中断期未被掩盖的时间缺口"所占比例。
这个差值不是实现精度问题，而是**口径选择**问题——必须显式声明，
否则四组对照的监管侧指标不可比。详见 ``docs/W7.8_中断期合规口径.md``。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["COMPLIANCE_CALIBERS", "compliance_two_calibers", "match_due_to_sent"]

#: 口径标识（报告与结果表中统一使用）
COMPLIANCE_CALIBERS: tuple[str, ...] = ("strict", "lenient")

#: 口径的中文名与判据说明（单一数据源，供报告/表/图共用）
CALIBER_SPECS: dict[str, dict[str, str]] = {
    "strict": {
        "name": "严格（规范口径）",
        "rule": "GB 46750：报送间隔 ≤ 1 s，时间缺口事后不可消除",
        "accepts_backfill": "否",
    },
    "lenient": {
        "name": "宽松（工程口径）",
        "rule": "恢复后在补报期限内补齐即计达标",
        "accepts_backfill": "是",
    },
}


def match_due_to_sent(due_times, sent_times, tol_s: float = 0.05
                      ) -> list[tuple[float, float | None]]:
    """把"应报送时刻"贪心匹配到"实际发出时刻"。

    对每个 due，取**最早的不早于 due** 的未占用 sent（一次发出只交割一次报送）。
    匹配不上的 due 返回 ``None``（该报送最终未送达）。

    Returns
    -------
    list[tuple[float, float | None]]
        ``(due, sent 或 None)`` 列表，按 due 升序。
    """
    due = sorted(float(x) for x in due_times)
    sent = sorted(float(x) for x in sent_times)
    out: list[tuple[float, float | None]] = []
    k = 0
    for d in due:
        while k < len(sent) and sent[k] < d - tol_s:
            k += 1                       # 早于本 due 的发送：已被更早的 due 占用
        if k < len(sent):
            out.append((d, sent[k]))
            k += 1
        else:
            out.append((d, None))
    return out


@dataclass
class ComplianceResult:
    """两口径下的合规判定结果。"""

    n_due: int
    n_on_time: int              # 严格达标：在 due + tol 内发出
    n_within_deadline: int      # 宽松达标：在 due + deadline 内发出
    n_never: int                # 两个口径都不达标
    rate_strict: float
    rate_lenient: float
    max_gap_s: float
    mean_delay_s: float
    gaps_s: list[float]

    @property
    def caliber_delta(self) -> float:
        """两口径达标率之差（= 中断期未被掩盖的缺口占比）。"""
        return self.rate_lenient - self.rate_strict

    def to_dict(self) -> dict:
        return {
            "n_due": self.n_due,
            "n_on_time": self.n_on_time,
            "n_within_deadline": self.n_within_deadline,
            "n_never": self.n_never,
            "rate_strict": self.rate_strict,
            "rate_lenient": self.rate_lenient,
            "caliber_delta": self.caliber_delta,
            "max_gap_s": self.max_gap_s,
            "mean_delay_s": self.mean_delay_s,
        }


def compliance_two_calibers(due_times, sent_times, *,
                            period_s: float = 1.0,
                            backfill_deadline_s: float = 5.0,
                            tol_s: float = 0.05) -> ComplianceResult:
    """两口径合规判定。

    Parameters
    ----------
    due_times:
        应有的报送时刻（s）。通常为 ``arange(0, T, period_s)``。
    sent_times:
        实际成功发出的时刻（s），升序或未排序皆可。
    period_s:
        报送周期（GB 46750 为 1 s）。
    backfill_deadline_s:
        宽松口径允许的补报期限（s）。
    tol_s:
        数值容差，避免浮点误判。
    """
    pairs = match_due_to_sent(due_times, sent_times, tol_s)
    delays = np.array([s - d for d, s in pairs if s is not None],
                      dtype=np.float64)
    gaps: list[float] = []
    for d, s in pairs:
        if s is None:
            gaps.append(float("inf"))
        else:
            gaps.append(float(max(0.0, s - d)))

    on_time = sum(1 for x in delays if x <= period_s + tol_s)
    within = sum(1 for x in delays if x <= backfill_deadline_s + tol_s)
    n = len(pairs)
    finite = [g for g in gaps if np.isfinite(g)]
    return ComplianceResult(
        n_due=n,
        n_on_time=int(on_time),
        n_within_deadline=int(within),
        n_never=int(n - within),
        rate_strict=(on_time / n) if n else 1.0,
        rate_lenient=(within / n) if n else 1.0,
        max_gap_s=float(max(finite) if finite else 0.0),
        mean_delay_s=float(delays.mean()) if delays.size else 0.0,
        gaps_s=finite,
    )
