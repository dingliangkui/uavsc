"""W7.2–7.5 四组对照实验运行器（结果集 A / B / C / D）。

设计原则：同一内核，只换决策规则
--------------------------------
五组共用**同一个**时隙级内核（容量 → 决策 φ → 发送计划 → 硬约束判定 → 计量），
唯一不同的是每时隙如何决定 ``phi``：

* ``lyap``   —— 调用 :class:`~uavsc.onboard.allocator.LyapunovAllocator`，
                queue-aware + 硬约束罚项，即"保障型联合分配"；
* ``static`` —— 用一个**离线调优得到的固定** ``phi``（S0/S1 口径下
                ``phi ≡ 1``，因为没有语义提炼就没有保真度旋钮）。

这样"公平"不是靠人工核对参数，而是**结构上保证**：换臂只换一行决策。

评价口径与 W5/W6 对齐
----------------------
* **可投递效用**：不可行时隙记 0（W6.1 统一口径）；
* **发送计划** ``bits_of(p,k,φ_k)``：与 W5 的 ``evaluate`` 完全同一套，
  因而 W7 结果与 W5/W6 数值可比；
* **容量**用 :func:`~uavsc.experiment.capacity.slot_capacity_bits` 的
  **积分模型**（W7.8 建立），取代 W5/W6 的"整时隙可用/不可用"二元判定。

机制的两条轴与 2×2 因子设计
----------------------------
===================  ====================  ====================
                     alloc=lyap            alloc=static
===================  ====================  ====================
**distill=S2**       (a) 完整方案            (d1) 仅语义提炼
**distill=S0**       (d2) 仅保障型分配        (c) 无语义基线
===================  ====================  ====================

标准 2×2 因子设计，可把总增益分解为主效应与交互效应（见 ``contrib.py``）：

* 语义主效应   ``[(a−d2) + (d1−c)] / 2``
* 分配主效应   ``[(a−d1) + (d2−c)] / 2``
* 交互效应     ``(a−d1) − (d2−c)``

交互效应显著为正 ⇒ 两项机制**互补、缺一不可**，这正是本论文要证的论断。

关于"不是稻草人"
----------------
(b) 与 (d1) 的静态参数在**同等离线预算**内调优（``offline_budget_evals``，
与 (a) 的配置库 96 配置相当）。(b) 的可调参数是**信源降频因子 θ**
（工程上"带宽不够就降频"）：它允许 (b) 把损失**均匀摊到所有信息**上；
而 (a) 是把损失**集中在语义不敏感处**。二者之差即语义手段的真实价值。
(c) 组按任务书规定**无参数可调空间**（θ=1），是最不利对照。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace

import numpy as np

from uavsc.onboard.allocator import (LyapunovAllocator, LyapunovConfig,
                                     make_arrivals)
from uavsc.experiment.caliber import caliber_rates
from uavsc.experiment.capacity import slot_capacity_bits
from uavsc.experiment.fair import FairConfig, load_fair_config
from uavsc.experiment.penalty import (PenaltyAllocator, PenaltyConfig,
                                      waterfill_phi)
from uavsc.shared.formulation import (CLASSES,
                                      BeidouQuota,
                                      Decision,
                                      OptParams,
                                      beidou_step,
                                      bits_of,
                                      evaluate,
                                      value_of)

__all__ = ["ArmSpec", "ARMS", "SUPPLEMENTARY_ARMS", "EXTRA_ARMS",
           "BEIDOU_ARMS", "ArmResult", "run_arm", "run_all_arms",
           "tune_static_phi", "tune_theta", "arm_matrix", "theta_of",
           "four_layer_coverage"]

#: 严格优先级（静态臂与容量分配顺序）
PRIORITY: tuple[str, ...] = ("c", "s", "t")


# --------------------------------------------------------------------
# 臂定义
# --------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    """一组对照的机制变量定义。"""

    key: str
    label: str
    distill: str                        # S0 / S1 / S2
    alloc: str                          # lyap / static
    theta: float | dict | None = 1.0    # 信源降频因子（None = 待离线调优）
    phi_fixed: dict[str, float] | None = None
    note: str = ""
    tuned_evals: int = 0                # 实际消耗的离线评估次数（预算审计用）
    lam: float | None = None            # 仅 penalty 臂使用：罚项权重 λ
    beidou: bool = False                # 是否启用北斗短报文（C7 窗口配额）
    beidou_frame_bits: int = 14000      # 区域短报文帧长
    beidou_window_s: float = 60.0       # 配额窗口
    beidou_max_frames: int = 1          # 每窗口帧数上限

    def with_tuning(self, theta=None, phi_fixed=None,
                    tuned_evals: int | None = None) -> "ArmSpec":
        return replace(self,
                       theta=self.theta if theta is None else theta,
                       phi_fixed=(self.phi_fixed if phi_fixed is None
                                  else phi_fixed),
                       tuned_evals=(self.tuned_evals if tuned_evals is None
                                    else tuned_evals))


#: 五组主对照（键与 ``params/w7_fair.yaml`` 的 arms 段一致）
ARMS: dict[str, ArmSpec] = {
    "a": ArmSpec("a", "(a) 完整方案：端侧语义提炼 + 保障型联合分配",
                 "S2", "lyap", 1.0, None, "分配、提炼与北斗补报全开",
                 beidou=True, beidou_frame_bits=14000,
                 beidou_window_s=60.0, beidou_max_frames=1),
    "b": ArmSpec("b", "(b) 比特级压缩 + 静态优先级（工程做法）",
                 "S1", "static", None, None,
                 "θ 在离线预算内调优；S1 无保真度旋钮，φ≡1"),
    "c": ArmSpec("c", "(c) 无语义基线：原始比特流 + 静态优先级",
                 "S0", "static", 1.0, None, "任务书规定无参数可调空间"),
    "d1": ArmSpec("d1", "(d1) 消融：仅语义提炼，无保障型分配",
                  "S2", "static", 1.0, None,
                  "固定 φ 在离线预算内调优（单点最优）"),
    "d2": ArmSpec("d2", "(d2) 消融：仅保障型分配，无语义提炼",
                  "S0", "lyap", 1.0, None, "φ≡1，仅保留在线分配与北斗补报",
                  beidou=True, beidou_frame_bits=14000,
                  beidou_window_s=60.0, beidou_max_frames=1),
}

#: 补充格点：为避开 S0 行的"地板效应"，额外跑 S1×lyap 单元格
SUPPLEMENTARY_ARMS: dict[str, ArmSpec] = {
    "b_lyap": ArmSpec("b_lyap", "(补充) S1 口径 + 保障型分配",
                      "S1", "lyap", None, None,
                      "仅用于交互效应稳健性检查，不进入主结论"),
}

#: 同口径分配机制对比臂：与 (a) 共用 S2 提炼口径，仅替换分配规则
EXTRA_ARMS: dict[str, ArmSpec] = {
    "e": ArmSpec("e", "(e) 罚函数版分配：硬约束入目标函数",
                 "S2", "penalty", 1.0, None,
                 "λ 在 96 次等量预算内调优", lam=1000.0,
                 beidou=True, beidou_frame_bits=14000,
                 beidou_window_s=60.0, beidou_max_frames=1),
    "f": ArmSpec("f", "(f) 逐类独立配额 + 注水：无跨业务协调",
                 "S2", "waterfill", 1.0, None,
                 "配额与时隙容量等分，类内取最大可行 φ",
                 beidou=True, beidou_frame_bits=14000,
                 beidou_window_s=60.0, beidou_max_frames=1),
}


#: 北斗可用性对照臂：g1 与 (a) 的唯一差别是**关闭**北斗补报
#: （(a) 已默认启用北斗，故此处为减法对照，量化北斗的边际贡献）
BEIDOU_ARMS: dict[str, ArmSpec] = {
    "g1": ArmSpec("g1", "(g1) 与 (a) 同内核但关闭北斗（单通道对照）",
                  "S2", "lyap", 1.0, None,
                  "与 (a) 的唯一差别是关闭北斗，用于量化北斗的边际贡献",
                  beidou=False),
}


def theta_of(spec: ArmSpec) -> dict[str, float]:
    """把 θ 归一化为逐类字典（标量则三类同值）。"""
    th = 1.0 if spec.theta is None else spec.theta
    if isinstance(th, dict):
        return {k: float(th.get(k, 1.0)) for k in CLASSES}
    return {k: float(th) for k in CLASSES}


@dataclass
class ArmResult:
    """一组运行的四层指标 + 逐时隙历史。"""

    key: str
    label: str
    spec: ArmSpec
    n_slots: int
    # 控制侧
    c_cmd_success: float = 0.0          # C2/C1：指令零语义错误且按时
    c_latency_p95_s: float = float("inf")   # 指令时延 P95（到达→完整送达）
    c_delivery_frac: float = 0.0        # 指令覆盖率（送达 bit / 需求 bit）
    # 监管侧（双口径，见 W7.8）
    s_compliance_strict: float = 0.0    # 1 Hz 全覆盖（θ_s = 1）
    s_compliance_lenient: float = 0.0   # 允许 5 s 补报窗口（θ_s ≥ 1/5）
    s_coverage: float = 0.0             # 实际报送覆盖率 θ_s（均值）
    s_field_completeness: float = 0.0   # 监管字段完整度（可行时隙 φ_s 均值）
    caliber_delta: float = 0.0
    # 任务侧
    t_delivery_frac: float = 0.0
    task_value: float = 0.0    # 系统侧
    deliverable_utility: float = 0.0
    feasible_frac: float = 0.0
    mean_bits_sent: float = 0.0
    mean_capacity_bits: float = 0.0
    solve_ms_mean: float = 0.0
    solve_ms_p99: float = 0.0
    online_budget_ms: float = 12.0
    beidou_frames: int = 0              # 北斗实际启用帧数（C7 窗口配额）
    beidou_bits: float = 0.0            # 北斗累计净荷（bit）
    history: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("spec", "history")}
        d["distill"] = self.spec.distill
        d["alloc"] = self.spec.alloc
        d["theta"] = self.spec.theta
        d["phi_fixed"] = self.spec.phi_fixed
        d["within_budget"] = self.within_budget
        return d

    @property
    def within_budget(self) -> bool:
        """在线复杂度预算：P99 决策耗时不得超过预算。"""
        return self.solve_ms_p99 <= self.online_budget_ms + 1e-9


# --------------------------------------------------------------------
# 参数与容量
# --------------------------------------------------------------------
def caliber_params(base: OptParams, distill: str,
                   theta: dict[str, float] | float = 1.0,
                   path: str | None = None) -> OptParams:
    """把 ``base.classes[k].b_s2`` 换成指定口径的 W1 实测码率。

    ``theta``（信源降频因子）**折进 b_s2**：降频等价于把该业务的计划
    发送量按比例下调，这样 :func:`~uavsc.shared.formulation.evaluate` 的
    C5 带宽判定才能看到降频后的真实需求（否则会按未降频的需求判不可行）。

    S0 / S1 口径下**不存在保真度旋钮**（没有语义提炼就无从调节 φ），
    故把 ``phi_min`` 一并钉到 1.0——这是"无语义"的物理含义，
    不是为了让对照变差而人为加的约束。
    """
    spec = caliber_rates(path)[distill]
    th = theta if isinstance(theta, dict) else {k: float(theta)
                                                for k in CLASSES}
    p = copy.deepcopy(base)
    for k in CLASSES:
        cs = p.classes[k]
        cs.b_s2 = float(spec.rates[k]) * float(th.get(k, 1.0))
        if distill != "S2":
            cs.phi_min = 1.0
            # C6 算力预算是**端侧语义提炼**的预算：不提炼就不该被 C6 卡住。
            # 若照搬 φ=1 的代价曲线，S0/S1 组会因"算力超限"而非"带宽超限"
            # 被判不可行——那是把提炼的代价错记到不提炼的方案头上。
            a, g, _c0 = p.cost[k]
            p.cost[k] = (0.0, g, 0.0)
            del a
    return p


# --------------------------------------------------------------------
# 单组运行
# --------------------------------------------------------------------
def _c_event_times(traffic_path, duration_s: float, *, seed: int
                   ) -> np.ndarray:
    """c 类指令事件的到达时刻（s），用于计算指令时延与覆盖率。

    与四组共用的流量种子绑定——同一事件序列、不同组的送达表现，
    这样"指令时延"才是可比的对照指标。
    """
    from uavsc.traffic.generator import TrafficConfig, TrafficGenerator
    cfg_t = TrafficConfig.from_yaml(traffic_path)
    ev = TrafficGenerator(cfg_t, seed=seed).generate(duration_s)
    return np.sort(np.asarray(ev.get("c", np.zeros(0)), dtype=np.float64))


def run_arm(spec: ArmSpec, params: OptParams, link: dict, traffic_path,
            cfg: FairConfig | None = None, *,
            seed: int | None = None, duration_s: float | None = None,
            link_override: dict | None = None,
            collect_history: bool = True) -> ArmResult:
    """运行一组对照，返回四层指标。

    Parameters
    ----------
    link_override:
        用于 7.7 边界扫描：替换冻结 L(t) 的速率序列（如整体降档），
        其余（可用性、仰角、中断窗口）保持不变。
    """
    cfg = cfg or load_fair_config()
    slot = cfg.slot_s
    dur = float(duration_s or cfg.duration_s)
    lk = link_override if link_override is not None else link

    th = theta_of(spec)
    p = caliber_params(params, spec.distill, th)
    cap_seq = slot_capacity_bits(lk, slot, params.eta)
    n = int(min(cap_seq.size, round(dur / slot)))
    c_event_times = _c_event_times(traffic_path, dur,
                                   seed=cfg.traffic_seed if seed is None
                                   else seed)

    # 与 W6 收敛实验同口径：在线臂喂真实到达序列（队列才有意义）。
    # 若传零到达，Lyapunov 退化为逐时隙纯效用最大化，"队列感知"名存实亡，
    # 5.2 的 (a) 与 5.3 的在线解也就不可比。
    arr_seq = None
    if spec.alloc in ("lyap", "penalty"):
        arr_seq = make_arrivals(traffic_path, dur, slot,
                                cfg.traffic_seed if seed is None else seed)

    alloc = None
    if spec.alloc == "lyap":
        alloc = LyapunovAllocator(p, LyapunovConfig(slot_s=slot))
    elif spec.alloc == "penalty":
        alloc = PenaltyAllocator(
            p, PenaltyConfig(slot_s=slot,
                             lam=float(spec.lam if spec.lam is not None
                                       else 20.0)))
    q = {k: 0.0 for k in CLASSES}          # 队列（bit），供 lyap 决策使用

    # ---- 北斗短报文令牌桶（C7 的跨时隙窗口形式）----------------------
    quota = BeidouQuota(frame_bits=spec.beidou_frame_bits,
                        window_s=spec.beidou_window_s,
                        max_frames=spec.beidou_max_frames, slot_s=slot)
    tokens = float(quota.max_frames) if spec.beidou else 0.0
    s_backlog = 0.0                        # 中断期未投递的 s 类下界欠账
    n_beidou = 0                           # 累计启用帧数
    beidou_bits_total = 0.0
    phi_min = {k: float(p.classes[k].phi_min) for k in CLASSES}
    min_bits = float(sum(bits_of(p, k, phi_min[k]) for k in CLASSES))
    s_min_bits = float(bits_of(p, "s", phi_min["s"]))

    obj: list[float] = []
    feas: list[bool] = []
    ms: list[float] = []
    bits: list[float] = []
    phi_h: dict[str, list[float]] = {k: [] for k in CLASSES}
    s_cov: list[float] = []                # 本时隙监管报送覆盖率
    c_ok: list[bool] = []
    t_ok: list[bool] = []
    c_sent_bits = 0.0                      # 实际发出的指令 bit
    c_dem_bits = 0.0                       # 需求的指令 bit
    c_lat: list[float] = []                # 指令时延（到达→完整送达）
    phi_s_feas: list[float] = []           # 可行时隙的 φ_s（监管字段完整度）

    for i in range(n):
        cap_sat = float(cap_seq[i])
        # 北斗触发判据与 run_lyapunov 共用（避免两处实现漂移）
        tokens, n_b, carried = beidou_step(quota, tokens, cap_sat, min_bits,
                                           s_backlog, enabled=spec.beidou)
        if n_b:
            n_beidou += 1
            beidou_bits_total += carried

        cap = cap_sat + carried
        # 卫星侧折算率单列；北斗净荷经 extra_bits 传入，避免重复计入
        r_eff = cap_sat / (params.eta * slot) if cap_sat > 1e-9 else 0.0
        avail = cap > 1e-9

        t0 = time.perf_counter()
        arr_i = ({k: float(arr_seq[k][i]) for k in CLASSES}
                 if arr_seq is not None else {k: 0.0 for k in CLASSES})
        if spec.alloc == "lyap":
            st = alloc.step(arr_i, r_eff, avail, cfg.compute_tops,
                            extra_bits=carried)
            phi = dict(st["decision"].phi)
        elif spec.alloc == "penalty":
            st = alloc.step(arr_i, r_eff, avail, cfg.compute_tops,
                            extra_bits=carried)
            phi = dict(st["decision"].phi)
        elif spec.alloc == "waterfill":
            phi = waterfill_phi(p, cap, cfg.compute_tops)
        else:
            if spec.distill == "S2":
                # 固定 φ 由离线调优给出，但不得低于硬下界（C1/C3 的物理含义）
                phi = {k: max(float((spec.phi_fixed or {}).get(k, 1.0)),
                              p.classes[k].phi_min) for k in CLASSES}
            else:
                # S0 / S1 口径没有语义提炼 ⇒ 没有保真度旋钮，φ ≡ 1
                phi = {k: 1.0 for k in CLASSES}
        ms.append((time.perf_counter() - t0) * 1e3)

        # θ 已折进 b_s2，故 bits_of 即降频后的发送计划
        plan = {k: bits_of(p, k, phi[k]) for k in CLASSES}
        res = evaluate(p, Decision(phi=phi, use_beidou=bool(n_b)), r_eff,
                       avail, cfg.compute_tops, slot, n_b=n_b, quota=quota,
                       demand_bits=(carried if n_b else float("inf")))
        # 发送计划须同时满足硬约束（C1/C3/C5/C6）与积分容量
        ok = bool(res.feasible) and sum(plan.values()) <= cap + 1e-6
        feas.append(ok)
        for k in CLASSES:
            phi_h[k].append(phi[k])
        bits.append(sum(plan.values()) if ok else 0.0)

        # ---- 控制侧：指令覆盖率与时延（按到达事件逐条交割）----
        for tc in c_event_times:
            if i * slot <= tc < (i + 1) * slot:
                c_dem_bits += plan["c"]
                if ok:
                    c_sent_bits += plan["c"]
                    c_lat.append((i + 1) * slot - tc)

        if ok:
            for k in CLASSES:
                q[k] = max(0.0, q[k] - plan[k])
            obj.append(sum(p.classes[k].w * value_of(p, k, phi[k]) * th[k]
                           for k in CLASSES))
            s_cov.append(th["s"])
            c_ok.append("C1:P_e^c>0" not in (res.violations or []))
            t_ok.append(th["t"] >= 1.0 - 1e-9)
            phi_s_feas.append(phi["s"])
            if carried > 1e-9:
                s_backlog = max(0.0, s_backlog - carried)
        else:
            obj.append(0.0)               # 可投递效用：不可行记 0
            s_cov.append(0.0)
            c_ok.append(False)
            t_ok.append(False)
            for k in CLASSES:
                q[k] += plan[k]           # 不可行：积压（供后续时隙决策）
            # 中断期未投递的 s 下界需求计入欠账，供后续北斗补报
            s_backlog += max(0.0, s_min_bits - cap_sat)

    ms_arr = np.asarray(ms) if ms else np.zeros(1)
    feas_arr = np.asarray(feas) if feas else np.zeros(1)
    # 监管侧双口径。注意区分两个不同的量：
    #   coverage θ_s —— **覆盖率**（每秒的报送是否都真的发了）：降频会直接砍它；
    #   fidelity φ_s —— **保真度**（发了的报文精度）：提炼才会动它。
    # 只看"本时隙 s 有 bit 发出"会把降频后的零星 bit 误判为达标。
    cov = np.asarray(s_cov) if s_cov else np.zeros(1)
    strict = float(np.mean(cov >= 1.0 - 1e-9))
    lenient = float(np.mean(cov >= 1.0 / max(int(round(5.0 / slot)), 1)
                            - 1e-9))

    return ArmResult(
        key=spec.key, label=spec.label, spec=spec, n_slots=n,
        c_cmd_success=float(np.mean(c_ok)) if c_ok else 0.0,
        c_latency_p95_s=(float(np.percentile(c_lat, 95)) if c_lat
                         else float("inf")),
        c_delivery_frac=(c_sent_bits / c_dem_bits) if c_dem_bits > 1e-9
        else 0.0,
        s_compliance_strict=strict,
        s_compliance_lenient=lenient,
        s_coverage=float(cov.mean()),
        caliber_delta=lenient - strict,
        s_field_completeness=(float(np.mean(phi_s_feas)) if phi_s_feas
                              else 0.0),
        t_delivery_frac=float(np.mean(t_ok)) if t_ok else 0.0,
        task_value=float(np.mean(obj)) if obj else 0.0,
        deliverable_utility=float(np.mean(obj)) if obj else 0.0,
        feasible_frac=float(feas_arr.mean()),
        mean_bits_sent=float(np.mean(bits)) if bits else 0.0,
        mean_capacity_bits=float(np.mean(cap_seq[:n])) if n else 0.0,
        solve_ms_mean=float(ms_arr.mean()),
        solve_ms_p99=float(np.percentile(ms_arr, 99)),
        online_budget_ms=cfg.online_budget_ms,
        beidou_frames=int(n_beidou),
        beidou_bits=float(beidou_bits_total),
        history=({"obj": obj, "feasible": feas, "solve_ms": ms,
                  "phi": phi_h, "cap_bits": cap_seq[:n].tolist(),
                  "c_latency": c_lat}
                 if collect_history else {}),
    )


# --------------------------------------------------------------------
# 离线调优（同等复杂度预算）
# --------------------------------------------------------------------
def _phi_grid(n_eval: int, lo: dict[str, float] | None = None
              ) -> list[dict[str, float]]:
    """固定 φ 三维网格，总评估数不超过预算。

    ``lo`` 给出每类的下界（硬约束 φ_min）；网格只在可行区间内取点，
    避免把有限的评估预算浪费在必然被夹紧到边界的点上。
    """
    k = 2
    while (k + 1) ** 3 <= n_eval:
        k += 1
    lo = lo or {}
    ax = {c: np.linspace(float(lo.get(c, 0.0)), 1.0, k) for c in CLASSES}
    return [{"c": float(a), "s": float(b), "t": float(c)}
            for a in ax["c"] for b in ax["s"] for c in ax["t"]][:n_eval]


def _lex_score(res: ArmResult, objective: str) -> tuple[float, float]:
    """词典序打分：先看主目标，平局时看次目标。

    **为什么必须词典序**：W7.7 求"监管优先"下的可行性下界时，主目标是
    监管达标率。若只用严格 ``>`` 比较，网格里**第一个**恰好达标（例如
    把 θ_c/θ_t 压到 1e-4）的点会被永久锁定，此后即使同一达标率下
    效用差 2.6 倍也不会被替换。曾实测到 R=120000 bps 时 (b) 组效用
    被冻结在 0.3703，而 θ=1 可达 0.9703——同一个达标率，差 2.6 倍。
    """
    if objective == "compliance":
        return (res.s_compliance_strict, res.deliverable_utility)
    return (res.deliverable_utility, res.s_compliance_strict)


def _theta_axis(lo: float = 1e-4, hi: float = 1.0, n: int = 16,
                anchors: tuple[float, ...] = ()) -> list[float]:
    """θ 候选轴：对数网格 + 解析锚点（去重排序）。"""
    base = [float(x) for x in np.logspace(np.log10(lo), np.log10(hi), n)]
    vals = sorted(set([round(v, 12) for v in list(base) + list(anchors)]))
    return [v for v in vals if 1e-9 < v <= 1.0 + 1e-12]


def _window_capacity_mean(params: OptParams, link: dict, cfg: FairConfig,
                         duration_s: float | None) -> float:
    """评估窗口内的平均时隙容量（bit）。

    **必须在同一时间窗上算**：若用整条 L(t) 的均值（892 bit）而评估只跑
    前 120 s（该段恰为 600 bps 档，540 bit），锚点会系统性地过于激进，
    所有起点都不可行。曾因此让坐标下降再次卡死。
    """
    seq = slot_capacity_bits(link, cfg.slot_s, params.eta)
    if duration_s:
        n = int(min(seq.size, round(float(duration_s) / cfg.slot_s)))
        seq = seq[:n]
    return float(seq.mean()) if seq.size else 0.0


def _capacity_anchor(params: OptParams, link: dict, cfg: FairConfig,
                     distill: str,
                     duration_s: float | None = None) -> dict[str, float]:
    """解析锚点：把窗口平均容量整类地喂给某一类时的 θ。

    约束与目标在 θ 上都是线性的（Σ b_k θ_k ≤ cap，Σ w_k v_k θ_k），
    故单类独占容量即为单纯形顶点。把它作为锚点加入候选轴，
    是对 96 次评估预算的正当使用（仍只做评估，不做任何特权）。
    """
    cap = _window_capacity_mean(params, link, cfg, duration_s)
    spec = caliber_rates()[distill]
    return {k: min(1.0, cap / max(spec.rates[k], 1e-9)) for k in CLASSES}


def _theta_starts(params: OptParams, link: dict, cfg: FairConfig,
                  distill: str, pin: dict[str, float],
                  duration_s: float | None = None) -> list[dict[str, float]]:
    """坐标下降的**起始候选集**。

    为什么不能只从 θ=1 出发：S1/S0 的需求是最低档容量的 20–70 倍，
    任何**单坐标**移动都无法逃离不可行角点（把 θ_t 单独压到可行，
    θ_c+θ_s 仍远超容量）→ 坐标下降会错误地判定"无处可去"而停在 θ=1、
    效用 0。曾实测到这一现象，故显式给出四类解析起点：

    1. ``θ = 1``（不降频）；
    2. 三个**顶点**（容量整类给某一类，必然可行）；
    3. 一个**效用密度比例**起点：把容量按 ``w_k·v_k/b_k`` 的比例分给
       三类（线性规划贪心解的良好近似）。
    """
    cap = _window_capacity_mean(params, link, cfg, duration_s)
    spec = caliber_rates()[distill]
    b = {k: max(spec.rates[k], 1e-9) for k in CLASSES}
    w = {k: params.classes[k].w for k in CLASSES}
    out: list[dict[str, float]] = [{k: 1.0 for k in CLASSES}]
    for host in CLASSES:                       # 顶点
        out.append({k: min(1.0, cap / b[k]) if k == host else 0.0
                    for k in CLASSES})
    dens = {k: w[k] / b[k] for k in CLASSES}   # 效用密度
    tot = sum(dens.values())
    out.append({k: min(1.0, cap * dens[k] / tot / b[k]) for k in CLASSES})
    for th in out:
        for k, v in pin.items():
            th[k] = float(v)
    return out


def tune_static_phi(spec: ArmSpec, params: OptParams, link: dict,
                    traffic_path, cfg: FairConfig | None = None, *,
                    budget: int | None = None,
                    duration_s: float | None = None) -> ArmSpec:
    """在离线预算内为静态臂搜索**单点最优固定 φ**。

    预算 = ``cfg.offline_budget_evals``（默认 96，与 5.6 配置库求解量相当）。
    这是"同等复杂度预算"的量化兑现：静态臂省下的在线开销，
    只允许兑换成**等量**的离线搜索。
    """
    cfg = cfg or load_fair_config()
    n_eval = int(budget or cfg.offline_budget_evals)
    lo = {k: params.classes[k].phi_min for k in CLASSES}
    best: tuple[tuple[float, float], dict[str, float]] | None = None
    for phi in _phi_grid(n_eval, lo):
        r = run_arm(spec.with_tuning(phi_fixed=phi), params, link,
                    traffic_path, cfg, duration_s=duration_s,
                    collect_history=False)
        sc = _lex_score(r, "utility")
        if best is None or sc > best[0]:
            best = (sc, phi)
    return spec.with_tuning(phi_fixed=best[1]) if best else spec


def tune_theta(spec: ArmSpec, params: OptParams, link: dict, traffic_path,
               cfg: FairConfig | None = None, *, grid=None,
               per_class: bool = True, pin: dict[str, float] | None = None,
               objective: str = "utility",
               duration_s: float | None = None) -> ArmSpec:
    """为静态臂在离线预算内搜索信源降频因子 θ。

    ``per_class=True`` 时按三类分别搜索（等价于工程上的"固定配额" +
    静态优先级），这是对 (b) 组**有利**的设定——宁可让对照更强。

    ``pin`` 把某些类的 θ 钉住不参与搜索。7.7 求"比特级方案的可行性速率
    下界"时必须用它：任务书要求考察的是"**即使优先让码率给监管报送**，
    (b)(c) 是否守得住 C3"。若不钉住 ``s``，调优器会为了效用主动放弃
    1 Hz 报送（θ_s→0），得到的"下界"就没有物理含义了。

    ``objective="compliance"`` 时主目标改为监管达标率（用于下界分析），
    并用**词典序**在达标率平局时按效用择优（见 :func:`_lex_score`）。

    搜索策略：**坐标下降**（每轮固定其他类，只扫一类），候选轴为
    对数网格 ∪ 解析锚点。相比固定的 4 点三维网格（64 次评估、分辨率
    仅 1.34 倍），同预算下分辨率提高一个量级以上——此前因网格过粗
    低估 (b) 组能力约 3 倍，对"对照不是稻草人"的承诺是实质性损害。
    """
    cfg = cfg or load_fair_config()
    pin = dict(pin or {})
    budget = int(cfg.offline_budget_evals)
    free = [k for k in CLASSES if k not in pin]
    starts = _theta_starts(params, link, cfg, spec.distill, pin, duration_s)
    n_start = len(starts)
    n_axis = max(4, (budget - n_start) // max(2 * len(free), 1))
    anchors = _capacity_anchor(params, link, cfg, spec.distill, duration_s) \
        if per_class else {}
    axes = {k: _theta_axis(n=n_axis, anchors=(anchors.get(k, 1.0),))
            for k in free}
    n_evals = [0]

    def _evaluate(th: dict[str, float]):
        n_evals[0] += 1
        return run_arm(spec.with_tuning(theta=th), params, link,
                       traffic_path, cfg, duration_s=duration_s,
                       collect_history=False)

    best: object = None
    best_th: dict[str, float] | None = None
    for th in starts:                          # 从解析起点中选最优
        r = _evaluate(th)
        if best is None or _lex_score(r, objective) > _lex_score(best,
                                                                objective):
            best, best_th = r, th
    for _sweep in range(2):                    # 至多两轮坐标扫描
        improved = False
        for k in free:
            for v in axes[k]:
                if n_evals[0] >= budget:
                    break
                cand = dict(best_th)
                cand[k] = float(v)
                r = _evaluate(cand)
                if _lex_score(r, objective) > _lex_score(best, objective):
                    best, best_th = r, cand
                    improved = True
        if not improved or n_evals[0] >= budget:
            break
    # 兜底：若仍不可行（例如窗口内容量比锚点更紧），沿最优起点几何收缩。
    # 单坐标扫描在"处处不可行"时无路可走，但整体等比收缩一定能进入可行域。
    if best is not None and best.deliverable_utility <= 1e-12:
        for f in (0.5, 0.25, 0.1, 0.03, 0.01):
            if n_evals[0] >= budget:
                break
            cand = {k: max(1e-6, v * f) for k, v in best_th.items()}
            r = _evaluate(cand)
            if _lex_score(r, objective) > _lex_score(best, objective):
                best, best_th = r, cand
    return spec.with_tuning(theta=best_th, tuned_evals=n_evals[0])


def run_all_arms(params: OptParams, link: dict, traffic_path,
                 cfg: FairConfig | None = None, *,
                 duration_s: float | None = None,
                 arms: dict[str, ArmSpec] | None = None,
                 supplementary: bool = True) -> dict[str, ArmResult]:
    """先调优后运行：静态臂调 φ、可用 θ 的臂调 θ，其余直接运行。"""
    cfg = cfg or load_fair_config()
    src = dict(arms or ARMS)
    if supplementary:
        for k, v in SUPPLEMENTARY_ARMS.items():
            src.setdefault(k, v)
    for k, v in list(src.items()):
        if v.theta is None:
            # 静态臂的可调参数是信源降频因子（工程做法："带宽不够就降频"）
            src[k] = tune_theta(v, params, link, traffic_path, cfg,
                                duration_s=duration_s)
        elif (v.phi_fixed is None and v.alloc == "static"
              and v.distill == "S2"):
            # 语义口径下的静态臂：固定 φ 单点调优
            src[k] = tune_static_phi(v, params, link, traffic_path, cfg,
                                     duration_s=duration_s)
        # 其余（S0/S1 静态臂、lyap 臂）无待调参数
    return {k: run_arm(v, params, link, traffic_path, cfg,
                       duration_s=duration_s)
            for k, v in src.items()}


def arm_matrix(res: dict[str, ArmResult], metric: str = "deliverable_utility"
               ) -> dict[str, dict[str, float | None]]:
    """按「提炼口径 × 分配机制」排布某指标，便于看 2×2（3×2）因子结构。"""
    out: dict[str, dict[str, float | None]] = {}
    for r in res.values():
        out.setdefault(r.spec.distill, {})[r.spec.alloc] = getattr(r, metric)
    return out


#: 四层指标 → W3.5 METRIC_SPECS 中的对应项与来源
#:   "arm"      —— 本层（分配层）直接产出；
#:   "proxy"    —— 本层给出语义等价的代理量（已在报告注明为代理）；
#:   "external" —— 需闭环/失真管线，不在分配层职责内，指向产出它的周次。
_LAYER_COVERAGE: dict[str, list[tuple[str, str, str]]] = {
    "控制侧": [
        ("command_success_rate", "c_cmd_success", "arm"),
        ("closed_loop_period_ms_mean/p95", "—", "external: W3.2 loop.py"),
        ("waypoint_error_m_mean/max", "—", "external: W3.4 语义失真"),
        ("mission_time_s", "—", "external: W3.2 loop.py"),
        ("pos_error_accum_m", "—", "external: W3.4 语义失真"),
        ("telem_aoi_ms_mean/p95", "—", "external: W3.5 metrics.py"),
        ("(W7 增补) 指令时延 P95", "c_latency_p95_s", "arm"),
        ("(W7 增补) 指令覆盖率", "c_delivery_frac", "arm"),
    ],
    "监管侧": [
        ("report_interval_compliance", "s_compliance_strict/lenient", "arm"),
        ("report_count", "s_coverage", "arm"),
        ("field_completeness", "s_field_completeness", "proxy"),
        ("spatiotemporal_integrity", "—", "external: W4.4 gnss_coupling"),
    ],
    "任务侧": [
        ("(W7 定义) 任务语义交付率", "t_delivery_frac", "arm"),
        ("(W7 定义) 任务价值（可投递效用）", "task_value", "arm"),
    ],
    "系统侧": [
        ("(W7 定义) 可行率", "feasible_frac", "arm"),
        ("(W7 定义) 平均发送/容量 bit", "mean_bits_sent/mean_capacity_bits",
         "arm"),
        ("(W7 定义) 决策耗时 mean/P99", "solve_ms_mean/solve_ms_p99", "arm"),
        ("(W7 定义) 复杂度预算符合性", "within_budget", "arm"),
    ],
}


def four_layer_coverage() -> dict:
    """7.2 验收项「四层指标完整」的可审计覆盖表。

    分配层（W7 五组）能诚实产出的指标在此列明；需要闭环/失真管线的指标
    **不假装产出**，改为标注其真实出处。评审者据此判断"完整"的含义，
    而不是看一张列了 13 个指标名却只有 2 个有值的表。
    """
    rows: list[dict] = []
    n_arm = n_proxy = n_ext = 0
    for layer, items in _LAYER_COVERAGE.items():
        for spec_name, field, prov in items:
            rows.append({"layer": layer, "w35_spec": spec_name,
                         "w7_field": field, "source": prov})
            if prov == "arm":
                n_arm += 1
            elif prov == "proxy":
                n_proxy += 1
            else:
                n_ext += 1
    return {"rows": rows, "n_total": len(rows), "n_arm": n_arm,
            "n_proxy": n_proxy, "n_external": n_ext,
            "layers": list(_LAYER_COVERAGE)}
