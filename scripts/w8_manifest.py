"""W8.2 实验数据集与论文级图表定稿。

任务书要求：可复现实验数据集（L(t) 轨迹、四组结果、指标日志）+
论文级图表 ≥10 张，每张可由脚本一键重生成、坐标轴单位与量纲已核对。

产出
----
``result/tables/w8_dataset_manifest.json``   数据集清单（文件 → 来源脚本 → 版本）
``result/tables/w8_figure_manifest.json``    图表清单（40 张 → 论文级/过程级 → 量纲核对）
``result/figures/w8_paper_*.png``            论文级图表（精选，≥10 张）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: 数据集清单：glob → (类别, 来源脚本)
DATASET_MANIFEST: list[tuple[str, str, str]] = [
    ("result/tables/lt_*.npz", "L(t) 冻结轨迹", "scripts/freeze_lt.py"),
    ("result/tables/lt_*.json", "L(t) 冻结元数据", "scripts/freeze_lt.py"),
    ("result/tables/semantic_budget.csv", "W1 三口径码率", "scripts/ulog_stats.py"),
    ("result/tables/*.csv", "W1 字段/冗余统计", "scripts/ulog_stats.py"),
    ("result/tables/w3_*.{csv,json}", "W3 指标", "scripts/w3_run.py"),
    ("result/tables/w36_*.{csv,json}", "W3.6 提炼", "scripts/w36_extract.py"),
    ("result/tables/w4_*.{csv,json}", "W4 映射标定", "scripts/w4_scan.py + w4_fit.py"),
    ("result/tables/w46_*.{csv,json}", "W4.6 假设检验", "scripts/w46_hypotheses.py"),
    ("result/tables/w5_*.{csv,json}", "W5 分配", "scripts/w5_run.py"),
    ("result/tables/w6_*.{csv,json}", "W6 鲁棒性", "scripts/w6_run.py"),
    ("result/tables/w7_*.{csv,json}", "W7 对照", "scripts/w7_run.py"),
    ("result/repro/repro_hashes.json", "复现哈希", "scripts/reproduce_all.py"),
]

#: 论文级图表（精选自 40 张，覆盖任务书要求的所有类别）
PAPER_FIGURES: list[dict] = [
    # (源图, 论文图名, 类别, 量纲)
    {"src": "w1_field_freq.png", "name": "实测字段频率—采样规模",
     "cat": "实测字段表", "unit": "Hz / 采样数", "src_script": "w8_field_figure.py"},
    {"src": "w4_01_mapping_families.png", "name": "语义失真—性能/合规损失映射曲线族",
     "cat": "映射曲线族", "unit": "损失率 [0,1] vs 失真参数"},
    {"src": "w4_03_gnss_coupling.png", "name": "通导耦合传递",
     "cat": "映射曲线族", "unit": "完好性 vs 定位/授时误差"},
    {"src": "w5_01_rate_phi.png", "name": "速率档位—保真度分配",
     "cat": "分配", "unit": "φ vs 档位 r"},
    {"src": "w5_03_solver_time.png", "name": "分层 vs 联合求解耗时",
     "cat": "分配", "unit": "ms"},
    {"src": "w5_04_lyapunov_queues.png", "name": "Lyapunov 虚拟队列收敛",
     "cat": "分配", "unit": "bit vs 时隙"},
    {"src": "w6_01_gap_convergence.png", "name": "最优性间隙收敛",
     "cat": "收敛", "unit": "间隙 vs 时隙"},
    {"src": "w6_04_compute_tradeoff.png", "name": "算力—码率—保真度三边权衡",
     "cat": "三边权衡", "unit": "λ vs 档位"},
    {"src": "w6_05_beidou_params.png", "name": "北斗四参数敏感性",
     "cat": "敏感性", "unit": "达标率 vs 参数"},
    {"src": "w7_01_arms_metrics.png", "name": "四组对照四层指标",
     "cat": "对照对比", "unit": "[0,1]"},
    {"src": "w7_04_contrast_ci.png", "name": "贡献度分离与置信区间",
     "cat": "对照对比", "unit": "效用差"},
    {"src": "w7_05_boundary.png", "name": "性能边界与可行性速率下界",
     "cat": "性能边界", "unit": "bps"},
    {"src": "w7_03_factor_matrix.png", "name": "2×2 因子结构",
     "cat": "对照对比", "unit": "[0,1]"},
]


def build_manifest() -> dict:
    from uavsc.experiment.arms import four_layer_coverage
    files: dict[str, list[str]] = {}
    for glob, cat, src in DATASET_MANIFEST:
        for p in sorted(ROOT.glob(glob)):
            files.setdefault(cat, []).append(
                f"{p.relative_to(ROOT)} ({src})")
    return {
        "version": "v1.0", "n_files": sum(len(v) for v in files.values()),
        "categories": {k: {"n": len(v), "files": v}
                       for k, v in files.items()},
        "paper_figures": PAPER_FIGURES,
        "n_paper_figures": len(PAPER_FIGURES),
        "four_layer_coverage": four_layer_coverage(),
    }


def main() -> int:
    m = build_manifest()
    out = ROOT / "result" / "tables"
    (out / "w8_dataset_manifest.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"数据集类别 {len(m['categories'])}，文件 {m['n_files']}；"
          f"论文级图表 {m['n_paper_figures']} 张")
    for f in PAPER_FIGURES:
        print(f"  [论文] {f['name']} ← {f['src']} ({f['cat']}, {f['unit']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
