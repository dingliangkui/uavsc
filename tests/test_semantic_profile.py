"""W5.6 语义配置库「阶段参数化」扩展的测试（W4.6 结论落地）。

覆盖：固定核心 + 阶段外延的构造规则、查表、持久化，以及
`ground.library ↔ onboard.*` 循环依赖已解除（任意导入顺序）。
"""

from __future__ import annotations

import importlib
import sys

import pytest

from uavsc.ground.semantic_profile import (PHASES,
                                           SemanticProfileTable,
                                           build_semantic_profiles,
                                           load_w46_conditional_fields)


def _rows():
    return [
        {"field": "vehicle_land_detected:landed", "category": "起降",
         "in_scenes": ["地面"], "out_scenes": ["爬升", "下降", "巡航/悬停"]},
        {"field": "vehicle_command:param4", "category": "指令",
         "in_scenes": ["地面", "爬升", "巡航/悬停"], "out_scenes": ["下降"]},
    ]


def test_core_excludes_conditional_fields():
    tab = build_semantic_profiles(
        phi_required={"a:x", "b:y", "vehicle_land_detected:landed"},
        conditional_rows=_rows())
    # landed 是条件字段 → 不进核心；其余进核心
    assert "vehicle_land_detected:landed" not in tab.core
    assert {"a:x", "b:y"} <= tab.core


def test_fields_for_phase_is_core_plus_extension():
    tab = build_semantic_profiles(
        phi_required={"a:x", "vehicle_land_detected:landed"},
        conditional_rows=_rows())
    assert "vehicle_land_detected:landed" in tab.fields_for("地面")
    assert "vehicle_land_detected:landed" not in tab.fields_for("爬升")
    assert "a:x" in tab.fields_for("爬升")     # 核心恒在


def test_fields_for_code_maps_phase():
    tab = build_semantic_profiles(
        phi_required={"a:x", "vehicle_land_detected:landed"},
        conditional_rows=_rows())
    assert tab.fields_for_code(0) == tab.fields_for("地面")


def test_conditional_fields_outside_universe_ignored():
    tab = build_semantic_profiles(phi_required={"a:x"}, conditional_rows=_rows())
    assert all(f not in tab.core for f in
               ("vehicle_land_detected:landed", "vehicle_command:param4"))


def test_coverage_reports_sizes():
    tab = build_semantic_profiles(
        phi_required={"a:x", "vehicle_land_detected:landed"},
        conditional_rows=_rows())
    cov = tab.coverage()
    assert cov["core_size"] == 1
    assert cov["n_phases"] == 4
    assert cov["extension_size"]["地面"] == 1


def test_roundtrip_json(tmp_path):
    tab = build_semantic_profiles(
        phi_required={"a:x", "vehicle_land_detected:landed"},
        conditional_rows=_rows())
    p = tab.to_json(tmp_path / "prof.json")
    tab2 = SemanticProfileTable.from_json(p)
    for ph in tab.phases():
        assert tab2.fields_for(ph) == tab.fields_for(ph)


def test_phases_are_the_w46_phases():
    assert PHASES == {0: "地面", 1: "爬升", 2: "下降", 3: "巡航/悬停"}


def test_real_conditional_table_loads_and_builds():
    """真实 W4.6 产物存在时应可加载并给出非空核心。"""
    rows = load_w46_conditional_fields()
    if not rows:
        pytest.skip("w46_conditional_fields.csv 未生成")
    tab = build_semantic_profiles(conditional_rows=rows)
    assert len(tab.core) > 0
    assert len(tab.phases()) == 4
    # 核心字段不得出现在任何阶段外延中
    for ph in tab.phases():
        assert not (tab.conditional[ph] & tab.core)


# ---- 循环依赖回归 --------------------------------------------------------

def test_import_order_library_first():
    """先导入配置库不得触发 library↔allocator 循环依赖。"""
    for m in [k for k in list(sys.modules) if k.startswith("uavsc")]:
        del sys.modules[m]
    importlib.import_module("uavsc.ground.library")
    assert importlib.import_module("uavsc.onboard.allocator") is not None
    assert importlib.import_module("uavsc.onboard.policy_runtime") is not None


def test_import_order_runtime_first():
    for m in [k for k in list(sys.modules) if k.startswith("uavsc")]:
        del sys.modules[m]
    importlib.import_module("uavsc.onboard.policy_runtime")
    assert importlib.import_module("uavsc.ground.library") is not None
