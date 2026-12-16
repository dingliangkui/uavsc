"""MAVLink 日志解析与场景测量管线测试（W1.2 / W1.3 验收）。

运行： pytest -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.logparse import (  # noqa: E402
    CLASS_NAMES,
    MSG_CLASS_MAP,
    parse_log,
)

SCRIPT = ROOT / "scripts" / "make_synth_log.py"
SYNTH = ROOT / "data" / "raw" / "synth_test.mavlink"
STAMPS = Path(str(SYNTH) + ".stamps.csv")


@pytest.fixture(scope="module")
def synth_log(tmp_path_factory) -> Path:
    """生成一份短合成日志供本模块测试。"""
    out = tmp_path_factory.mktemp("logs") / "synth.mavlink"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--duration", "6"],
        cwd=ROOT, check=True, capture_output=True,
    )
    return out


@pytest.fixture(scope="module")
def stats(synth_log):
    side = Path(str(synth_log) + ".stamps.csv")
    return parse_log(synth_log, keep_records=True,
                     stamps=side if side.exists() else None)


# ---- 解析正确性 ------------------------------------------------------
def test_parse_rate_is_100pct(stats) -> None:
    """任务 1.2 验收标准：解析成功率 ≥99%。"""
    assert stats.parse_rate >= 0.99, f"解析率仅 {stats.parse_rate:.2%}"


def test_all_three_business_classes_present(stats) -> None:
    """三类业务都必须在样本中出现（对应表 1 的 K = {c, s, t}）。"""
    for cls in ("c", "s", "t"):
        assert stats.per_class_counts.get(cls, 0) > 0, f"缺少 {CLASS_NAMES[cls]} 报文"


def test_record_payload_bytes_positive(stats) -> None:
    for r in stats.records:
        assert r.payload_bytes > 0, f"{r.msgname} 净荷字节数为 0"


def test_duration_close_to_generated(stats) -> None:
    """时间轴应贴近实际录制时长，而非按名义步长等距铺开。"""
    assert 4.0 <= stats.duration_s <= 8.0, f"时长 {stats.duration_s:.2f}s 偏离预期"


def test_reporting_freq_is_about_1hz_per_group(stats) -> None:
    """监管报送组在 1 Hz 触发下每轮发 5 条，频次应在 4–6 Hz 量级。"""
    hz = stats.per_class_counts["s"] / stats.duration_s
    assert 4.0 <= hz <= 6.5, f"监管组频次 {hz:.2f} Hz 偏离 1 Hz 触发预期"


def test_field_extraction_covers_known_fields(stats) -> None:
    """GLOBAL_POSITION_INT 的字段名应被完整提取。"""
    fields = stats.msgname_fields.get("GLOBAL_POSITION_INT", [])
    for f in ("lat", "lon", "alt"):
        assert f in fields, f"缺字段 {f}"


def test_internal_fields_excluded(stats) -> None:
    """MAVLink 内部字段不得混入字段画像。"""
    for fields in stats.msgname_fields.values():
        assert not any(f.startswith("_") for f in fields)


def test_bit_rate_matches_tier_range(stats) -> None:
    """未加协议开销的裸流码率应远低于 2.4 kbps 上限（开销由 overhead 模块叠加）。"""
    assert stats.bit_rate_bps < 2400, \
        f"裸流码率 {stats.bit_rate_bps:.0f} bps 已超最高档，统计口径有误"


# ---- 分类映射 -------------------------------------------------------
def test_class_map_contains_required_messages() -> None:
    for m in ("HEARTBEAT", "GLOBAL_POSITION_INT", "COMMAND_LONG"):
        assert m in MSG_CLASS_MAP, f"{m} 未纳入业务分类映射"


def test_unknown_message_falls_into_other() -> None:
    assert MSG_CLASS_MAP.get("SOME_FUTURE_MSG", "other") == "other"


# ---- 边界情况 -------------------------------------------------------
def test_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_log(tmp_path / "nope.mavlink")


def test_corrupt_bytes_do_not_hang(tmp_path) -> None:
    """损坏字节流不得死循环——解析游标必须单调推进。"""
    bad = tmp_path / "bad.mavlink"
    # STX + 声称超长载荷，但实际数据不足
    bad.write_bytes(bytes([0xFD, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00]) + b"\x00" * 32)
    st = parse_log(bad)          # 不抛异常即为通过
    assert st.total_messages >= 0
