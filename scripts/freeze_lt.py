"""生成并冻结 L(t) 联合链路状态过程（W2.7，M1 里程碑）。

用法::

    python scripts/freeze_lt.py                        # 默认 1200 s / 20 ms
    python scripts/freeze_lt.py --duration 600 --dt 0.02
    python scripts/freeze_lt.py --seed 20261012

产出
----
``result/tables/lt_v<version>.npz``    状态数组（LT_FIELDS + events）
``result/tables/lt_v<version>.json``   元数据（种子/参数/版本哈希/汇总）

冻结语义：版本哈希由全部输入参数与种子计算。四组对照只要引用同一
``lt_v<version>`` 文件，就保证了"同一信道轨迹"——这是 W7 对照公平性
（任务 7.1）的技术基础。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavsc.channel.state import (LTParams, LinkStateProcess,  # noqa: E402
                                 load_all_configs)  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=1200.0,
                    help="L(t) 时长（秒）")
    ap.add_argument("--dt", type=float, default=0.02,
                    help="采样步长（秒）；须远小于最短中断 139 ms")
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--no-relay", action="store_true",
                    help="关闭星座接力（只跑单星真实几何，占空比约 3%）")
    ap.add_argument("--out", default=str(ROOT / "result" / "tables"))
    args = ap.parse_args()

    orbit_cfg, node, link_cfg, rate_cfg, ho_cfg, traffic_cfg = \
        load_all_configs(ROOT / "params")
    params = LTParams(duration_s=args.duration, dt_s=args.dt,
                      seed=args.seed,
                      constellation_relay=not args.no_relay)
    proc = LinkStateProcess(orbit_cfg, node, link_cfg, rate_cfg, ho_cfg,
                            traffic_cfg, params)

    print("=" * 78)
    print("W2.7  L(t) 联合链路状态过程 — M1 冻结")
    print("=" * 78)
    print(f"版本哈希 {proc.version}  种子 {params.seed}  "
          f"时长 {params.duration_s:.0f}s  步长 {params.dt_s*1e3:.0f}ms")
    print(f"星座接力 {'开' if params.constellation_relay else '关'}  "
          f"典型 pass 时长 {proc.pass_duration_s:.0f}s")

    state = proc.sample()
    summ = proc.summary(state)

    print("\n--- 几何与链路 ---")
    print(f"  仰角范围      [{summ['el_min_deg']:.1f}, {summ['el_max_deg']:.1f}]°"
          f"   均值 {summ['el_mean_deg']:.1f}°")
    print(f"  C/N0 范围     [{summ['cn0_min_db_hz']:.1f}, "
          f"{summ['cn0_max_db_hz']:.1f}] dBHz  均值 "
          f"{summ['cn0_mean_db_hz']:.1f} dBHz")

    print("\n--- 可用性 a(t) ---")
    print(f"  可用占比      {summ['available_frac']*100:.2f}%")
    print(f"  切换中断次数  {summ['outage_count']} 次  占空比 "
          f"{summ['outage_duty_cycle']*100:.3f}%")
    print(f"  失效归因      仰角 {summ['fail_elevation_frac']*100:.3f}% | "
          f"C/N0 {summ['fail_cn0_frac']*100:.3f}% | "
          f"中断 {summ['fail_outage_frac']*100:.3f}%")

    print("\n--- 速率档位 r(t) ---")
    print(f"  范围 [{summ['rate_min_bps']:.0f}, {summ['rate_max_bps']:.0f}] bps"
          f"   可用时均值 {summ['rate_mean_bps']:.0f} bps")
    for r in summ["tier_occupancy"]:
        tag = "不可用" if r["tier_bps"] == 0 else f"{r['tier_bps']:.0f} bps"
        print(f"    {tag:>10s}: {r['seconds']:7.1f}s  "
              f"({r['fraction']*100:5.2f}%)")

    print("\n--- 冻结 ---")
    npz, js = proc.freeze(args.out, state)
    print(f"[ok] {npz}")
    print(f"[ok] {js}")

    # 可复现性自检：同种子重采样须逐点相同
    state2 = proc.sample()
    identical = all(
        np.array_equal(state[k], state2[k])
        for k in ("el_deg", "cn0_db_hz", "outage", "rate_bps"))
    print(f"[check] 同种子重采样逐点一致：{'是' if identical else '否（异常）'}")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
