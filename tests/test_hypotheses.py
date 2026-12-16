"""可压缩性假设 H1/H2/H3 的检验测试。

这些测试的价值在于：把假设变成**可执行、可证伪**的判据，而不是
停留在文字表述。任何一项被推翻即对应技术路线失效，必须回到W2/W4 重做。

数据依赖：真实 ULog 样本（``data/raw/*.ulg``），缺失时相关测试 skip。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from uavsc.hypotheses import (H1_RHO_THRESHOLD, check_h1, check_h2, check_h3,
                               redundancy_ratio, theoretical_compression_floor)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ULGS = sorted(RAW.glob("*.ulg"))
ENTROPY_CSV = ROOT / "result" / "tables" / "feature_entropy.csv"
SET_JSON = ROOT / "params" / "semantic_min_sufficient_set.json"


def _load_required_fields() -> dict[str, set[str]]:
    """从 W1.4 交付物中读出各topic 的 required 字段集合。"""
    d = json.loads(SET_JSON.read_text(encoding="utf-8"))
    out = {}
    for v in d["classes"].values():
        for t in v["topics"]:
            out[t["topic"]] = set(t["required_fields"])
    return out


def _load_entropy() -> dict[str, dict[str, tuple[float, int]]]:
    """topic -> field -> (熵, 理想位宽)。"""
    if not ENTROPY_CSV.exists():
        return {}
    out: dict[str, dict[str, tuple[float, int]]] = {}
    with open(ENTROPY_CSV, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["topic"], {})[r["字段"]] = (
                float(r["归一化熵bit"]), int(float(r["理想位宽bit"])))
    return out


# ---- 纯函数单元测试（不依赖真实数据）------------------------------------

def test_redundancy_ratio_basic():
    assert redundancy_ratio(0.0, 32) == pytest.approx(1.0)
    assert redundancy_ratio(32.0, 32) == pytest.approx(0.0)
    assert redundancy_ratio(16.0, 32) == pytest.approx(0.5)


def test_redundancy_ratio_handles_zero_width():
    assert redundancy_ratio(5.0, 0) == 0.0


def test_entropy_estimate_bias_is_positive():
    """Miller–Madow 偏差下界应随样本数增加而减小。"""
    b1 = theoretical_compression_floor(100, 10)
    b2 = theoretical_compression_floor(10000, 10)
    assert b1 > b2 > 0


# ---- H1 检验 -------------------------------------------------------------

def test_h1_rejects_empty_data():
    r = check_h1({})
    assert not r.holds
    assert "无可用实测数据" in r.detail


def test_h1_fails_when_redundancy_too_low():
    r = check_h1({"topic_a": 0.10, "topic_b": 0.05})
    assert not r.holds
    assert r.statistic == pytest.approx(0.05)


def test_h1_passes_when_all_redundant():
    r = check_h1({"topic_a": 0.85, "topic_b": 0.92})
    assert r.holds
    assert r.statistic == pytest.approx(0.85)


@pytest.mark.skipif(not ULGS, reason="无真实 ULog 样本")
def test_h1_holds_on_real_data():
    """用真实日志实测：最小充分集的冗余率应显著高于阈值。"""
    req = _load_required_fields()
    ent = _load_entropy()
    if not ent:
        pytest.skip("feature_entropy.csv 未生成")
    rho = {}
    for topic, fields in req.items():
        if topic not in ent:
            continue
        h = b = 0
        for f in fields:
            if f in ent[topic]:
                eh, eb = ent[topic][f]
                h += eh
                b += eb
        if b > 0:
            rho[topic] = 1 - h / b
    if not rho:
        pytest.skip("样本中无可用冗余率数据")
    r = check_h1(rho, require_all=False)
    # 逐一断言：任一 topic 的冗余率不得低于阈值
    worst = min(rho.values())
    assert worst >= H1_RHO_THRESHOLD, (
        f"最小充分集冗余率 {worst:.3f} 低于阈值 {H1_RHO_THRESHOLD}，H1 面临风险")


# ---- H2 检验 -------------------------------------------------------------

def test_h2_requires_two_scenes():
    r = check_h2({"only_scene": {"a", "b"}})
    assert not r.holds
    assert "场景数不足" in r.detail


def test_h2_identical_scenes_pass():
    s = {"a", "b", "c"}
    r = check_h2({"s1": s, "s2": s, "s3": set(s)})
    assert r.holds
    assert r.statistic == pytest.approx(1.0)


def test_h2_detects_divergence():
    r = check_h2({"s1": {"a", "b"}, "s2": {"x", "y"}})
    assert not r.holds
    assert r.statistic == pytest.approx(0.0)


@pytest.mark.skipif(not ULGS, reason="无真实 ULog 样本")
def test_h2_is_measurable_on_real_data():
    """实测 H2：跨场景的 S* 相似度应可测（当前数据下预期不达标，
    这正是"须在线判定而非完全离线预置"的实证依据）。"""
    import glob
    import numpy as np
    from pyulog import ULog

    req = _load_required_fields()
    scenes = {}
    for f in sorted(glob.glob(str(RAW / "*.ulg"))):
        u = ULog(f)
        dd = {x.name: x for x in u.data_list}
        s = set()
        for topic, fields in req.items():
            if topic not in dd:
                continue
            data = dd[topic].data
            for fld in fields:
                if fld not in data:
                    continue
                a = np.asarray(data[fld], dtype=np.float64)
                a = a[np.isfinite(a)]
                if a.size < 10:
                    continue
                if np.unique(a).size >= 3:
                    s.add(f"{topic}:{fld}")
        scenes[Path(f).name] = s
    r = check_h2(scenes)
    # 无论成立与否，Jaccard 相似度必须落在[0,1] 且可计算
    assert 0.0 <= r.statistic <= 1.0
    assert r.detail != ""


# ---- H3 检验 -------------------------------------------------------------

def test_h3_fails_on_measured_over_budget():
    r = check_h3(measured_latency_ms=500.0, measured_tops=0.8)
    assert not r.holds


def test_h3_passes_within_budget():
    r = check_h3(measured_latency_ms=80.0, measured_tops=0.9)
    assert r.holds


def test_h3_partial_exceedance_still_fails():
    """算力超预算即使时延达标也不成立——两类瓶颈是"与"关系。"""
    r = check_h3(measured_latency_ms=80.0, measured_tops=3.0)
    assert not r.holds