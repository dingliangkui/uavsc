"""W9 探针：北斗短报文令牌桶 + 中断欠账补报（方案 A 可行性验证）。

目的（不改主路径）
------------------
在 (a) 臂上比较"北斗可用 / 不可用"两情形，检验：
  1. 把 C7 从逐时隙上限改为跨时隙配额（每 60 s 1 帧）后，n_B 是否真能被调度；
  2. 北斗补报对监管达标率与可投递效用的边际贡献有多大；
  3. 单步耗时的增量是否仍在 12 ms 预算内。

模型
----
* 令牌桶：每 ``window_s`` 补 1 帧，上限 ``max_frames``（与"1 帧/min"等价，
  上限为 1 时与滑动窗口约束等价，但无需保存 60 个时隙的历史）。
* 触发规则：当卫星时隙容量低于硬下界需求、或存在中断欠账时，若有令牌则
  启用一帧。北斗容量按"实际承载量"计（不超过整帧）。
* 欠账：卫星容量不足以投递 s 类下界需求时，差额计入 ``s_backlog``；
  补报成功则清零。

用法
----
    .venv/Scripts/python.exe scripts/w9_beidou_probe.py --duration 600
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                              # noqa: E402

from uavsc.experiment.arms import (ARMS, caliber_params,        # noqa: E402
                                   slot_capacity_bits, theta_of)
from uavsc.experiment.fair import load_fair_config               # noqa: E402
from uavsc.loop import load_frozen_link                          # noqa: E402
from uavsc.onboard.allocator import LyapunovAllocator, LyapunovConfig  # noqa: E402
from uavsc.shared.formulation import (CLASSES, Decision, bits_of,     # noqa: E402
                                      evaluate, value_of)

TRAFFIC = ROOT / "params" / "traffic.yaml"
OUT = ROOT / "result" / "tables"


def run_a_beidou(p, link, cfg, dur: float, *, beidou: bool,
                 frame_bits: int = 14000, window_s: float = 60.0,
                 max_frames: int = 1) -> dict:
    """(a) 臂 + 令牌桶北斗。beidou=False 即原口径。"""
    slot = cfg.slot_s
    th = theta_of(ARMS["a"])
    p = caliber_params(p, ARMS["a"].distill, th)
    cap_seq = slot_capacity_bits(link, slot, p.eta)
    n = int(min(cap_seq.size, round(dur / slot)))

    alloc = LyapunovAllocator(p, LyapunovConfig(slot_s=slot))
    tokens = float(max_frames)
    s_backlog = 0.0

    obj: list[float] = []
    feas: list[bool] = []
    ms: list[float] = []
    nb_seq: list[int] = []
    backfill_bits: list[float] = []
    backlog_seq: list[float] = []

    phi_min = {k: float(p.classes[k].phi_min) for k in CLASSES}
    min_bits = float(sum(bits_of(p, k, phi_min[k]) for k in CLASSES))
    s_min_bits = float(bits_of(p, "s", phi_min["s"]))

    for i in range(n):
        tokens = min(float(max_frames), tokens + slot / window_s)
        cap_sat = float(cap_seq[i])
        avail = cap_sat > 1e-9

        # 触发条件：卫星容量不足硬下界，或存在中断欠账
        want = beidou and tokens >= 1.0 - 1e-9 and (
            cap_sat + 1e-9 < min_bits or s_backlog > 1e-9)
        # 实际承载：当前缺口 + 欠账，不超过整帧
        need = max(0.0, min_bits - cap_sat) + s_backlog
        carried = min(float(frame_bits), need) if want else 0.0
        n_b = 1 if want else 0
        if want:
            tokens -= 1.0

        cap = cap_sat + carried
        r_eff = cap / (p.eta * slot) if cap > 1e-9 else 0.0

        t0 = time.perf_counter()
        st = alloc.step({k: 0.0 for k in CLASSES}, r_eff, cap > 1e-9,
                        cfg.compute_tops)
        phi = dict(st["decision"].phi)
        ms.append((time.perf_counter() - t0) * 1e3)

        res = evaluate(p, Decision(phi=phi), r_eff, cap > 1e-9,
                       cfg.compute_tops, slot)
        ok = bool(res.feasible)
        plan_bits = float(sum(bits_of(p, k, phi[k]) for k in CLASSES))
        ok = ok and plan_bits <= cap + 1e-6

        feas.append(ok)
        nb_seq.append(n_b)
        if ok:
            obj.append(float(sum(p.classes[k].w * value_of(p, k, phi[k])
                                 for k in CLASSES)))
            # 补报成功：欠账清零（本时隙运力覆盖了积压）
            if carried > 1e-9:
                s_backlog = max(0.0, s_backlog - carried)
                backfill_bits.append(min(carried, s_backlog + carried))
        else:
            obj.append(0.0)
            # 卫星侧未能投递的 s 下界需求计入欠账
            s_backlog += max(0.0, s_min_bits - max(0.0, cap_sat - 0.0))
        backlog_seq.append(s_backlog)

    ms_arr = np.asarray(ms)
    feas_arr = np.asarray(feas)
    return {
        "beidou": beidou,
        "duration_s": dur,
        "n_slots": n,
        "deliverable_utility": float(np.mean(obj)),
        "feasible_frac": float(feas_arr.mean()),
        "s_compliance_strict": float(feas_arr.mean()),
        "infeasible_slots": int(np.count_nonzero(~feas_arr)),
        "solve_ms_mean": float(ms_arr.mean()),
        "solve_ms_p99": float(np.percentile(ms_arr, 99)),
        "n_beidou_frames": int(np.sum(nb_seq)),
        "beidou_frame_slots": int(np.count_nonzero(nb_seq)),
        "backfill_mbits": float(np.sum(backfill_bits) / 1e6),
        "max_backlog_bits": float(np.max(backlog_seq)) if backlog_seq else 0.0,
        "mean_backlog_bits": float(np.mean(backlog_seq)) if backlog_seq else 0.0,
        "frame_bits": frame_bits,
        "window_s": window_s,
        "max_frames": max_frames,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--frame-bits", type=int, default=14000)
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--max-frames", type=int, default=1)
    args = ap.parse_args()

    from uavsc.shared.formulation import OptParams
    p = OptParams.from_yaml(ROOT / "params" / "w5_opt.yaml")
    link = load_frozen_link()
    cfg = load_fair_config()

    rows = []
    for flag in (False, True):
        t0 = time.time()
        d = run_a_beidou(p, link, cfg, args.duration, beidou=flag,
                         frame_bits=args.frame_bits, window_s=args.window,
                         max_frames=args.max_frames)
        d["wall_s"] = round(time.time() - t0, 1)
        rows.append(d)
        print(f"beidou={'on ' if flag else 'off'}: "
              f"U={d['deliverable_utility']:.4f} "
              f"可行={d['feasible_frac']:.4f} "
              f"帧数={d['n_beidou_frames']} "
              f"补报={d['backfill_mbits']:.2f}Mbit "
              f"P99={d['solve_ms_p99']:.1f}ms ({d['wall_s']}s)")

    off, on = rows
    print(f"[Δ] U {on['deliverable_utility'] - off['deliverable_utility']:+.4f} "
          f"可行 {on['feasible_frac'] - off['feasible_frac']:+.4f} "
          f"不可行时隙 {off['infeasible_slots']} → {on['infeasible_slots']}")

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"w9_beidou_probe_{int(args.duration)}s.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
