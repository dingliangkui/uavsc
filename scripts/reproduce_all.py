"""W8.1 全流程一键回归复现。

目标：在干净环境（`pip install -r requirements.txt`）下，用一条命令复现
W2–W7 的全部结果表与图表，并核对与冻结版本**逐点一致**。

用法::

    python scripts/reproduce_all.py                 # 复现全部 + 哈希比对
    python scripts/reproduce_all.py --check-only    # 只比对，不重跑
    python scripts/reproduce_all.py --no-check      # 只重跑，不比对

产出
----
``result/repro/repro_report.json``    逐脚本状态 + 产物哈希
``result/repro/repro_hashes.json``    冻结哈希清单（首次运行时生成）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
REPRO = ROOT / "result" / "repro"
HASHFILE = REPRO / "repro_hashes.json"

#: 复现管线（顺序敏感：上游产物被下游依赖）
#: 每项 = (阶段名, [脚本...], 是否产出图表)
PIPELINE: list[tuple[str, list[str], list[str]]] = [
    ("freeze", ["scripts/freeze_lt.py"], []),
    ("w2", ["scripts/w2_figures.py"], ["w2_*"]),
    ("w3", ["scripts/w3_run.py"], ["w3_*"]),
    ("w36", ["scripts/w36_extract.py"], ["w36_*"]),
    ("w4", ["scripts/w4_scan.py", "scripts/w4_fit.py"], ["w4_*"]),
    ("w46", ["scripts/w46_hypotheses.py"], ["w46_*"]),
    ("w5", ["scripts/w5_run.py"], ["w5_*"]),
    ("w6", ["scripts/w6_run.py"], ["w6_*"]),
    ("w7", ["scripts/w7_run.py"], ["w7_*"]),
    ("verify", ["scripts/verify_m1.py", "scripts/verify_m2.py"], []),
]

#: 参与哈希比对的结果文件（图 + 表）
HASHED_GLOBS: list[str] = [
    "result/tables/lt_*.npz", "result/tables/lt_*.json",
    "result/tables/w2_*.json", "result/tables/w2_*.csv",
    "result/tables/w3_*.json", "result/tables/w3_*.csv",
    "result/tables/w36_*.json", "result/tables/w4_*.json",
    "result/tables/w4_*.csv", "result/tables/w46_*.json",
    "result/tables/w5_*.json", "result/tables/w5_*.csv",
    "result/tables/w6_*.json", "result/tables/w6_*.csv",
    "result/tables/w7_*.json", "result/tables/w7_*.csv",
    "result/figures/*.png",
]


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _collect_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for g in HASHED_GLOBS:
        for p in sorted(ROOT.glob(g)):
            out[str(p.relative_to(ROOT))] = _hash(p)
    return out


def run_pipeline(no_check: bool) -> dict:
    report: dict = {"stages": {}, "ok": True}
    t0 = time.time()
    for name, scripts, _figs in PIPELINE:
        stage = {"scripts": {}, "ok": True}
        for s in scripts:
            t1 = time.time()
            r = subprocess.run([PY, str(ROOT / s)], cwd=ROOT,
                               capture_output=True, text=True)
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-2:]
            ok = r.returncode == 0
            stage["scripts"][s] = {
                "returncode": r.returncode, "ok": ok,
                "seconds": round(time.time() - t1, 1),
                "tail": tail if not ok else [],
            }
            if not ok:
                stage["ok"] = False
                report["ok"] = False
                print(f"[FAIL] {s}: rc={r.returncode}")
                print("\n".join(tail))
        report["stages"][name] = stage
        print(f"[{name}] {'ok' if stage['ok'] else 'FAIL'} "
              f"({sum(x['seconds'] for x in stage['scripts'].values()):.0f}s)")
    report["total_seconds"] = round(time.time() - t0, 1)

    if no_check:
        return report
    # 哈希比对
    REPRO.mkdir(parents=True, exist_ok=True)
    current = _collect_hashes()
    if HASHFILE.exists():
        frozen = json.loads(HASHFILE.read_text(encoding="utf-8"))
        diffs = {k: (frozen.get(k), current.get(k))
                 for k in sorted(set(frozen) | set(current))
                 if frozen.get(k) != current.get(k)}
        missing = {k: v for k, v in diffs.items() if v[0] is None}
        changed = {k: v for k, v in diffs.items() if v[0] is not None
                   and v[1] is not None}
        report["hash_compare"] = {
            "n_frozen": len(frozen), "n_current": len(current),
            "n_missing": len(missing), "n_changed": len(changed),
            "identical": not diffs,
            "missing": sorted(missing), "changed": sorted(changed),
        }
        report["ok"] = report["ok"] and not diffs
        print(f"[hash] 冻结 {len(frozen)} 项 vs 当前 {len(current)} 项："
              f"新增 {len(missing)} / 变化 {len(changed)} → "
              f"{'一致' if not diffs else '不一致'}")
    else:
        HASHFILE.write_text(json.dumps(current, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        report["hash_compare"] = {"frozen_created": len(current)}
        print(f"[hash] 首次运行，已冻结 {len(current)} 项哈希 → {HASHFILE.name}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        if not HASHFILE.exists():
            print("[skip] 尚无冻结哈希，先跑一次 generate 模式")
            return 1
        frozen = json.loads(HASHFILE.read_text(encoding="utf-8"))
        current = _collect_hashes()
        diffs = {k for k in set(frozen) | set(current)
                 if frozen.get(k) != current.get(k)}
        print(f"check-only: 冻结 {len(frozen)} / 当前 {len(current)} / "
              f"差异 {len(diffs)}")
        return 1 if diffs else 0
    report = run_pipeline(args.no_check)
    REPRO.mkdir(parents=True, exist_ok=True)
    (REPRO / "repro_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] 报告 → {REPRO / 'repro_report.json'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
