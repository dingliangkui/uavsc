"""W5.4 POMDP 对比基线（轻量表格型 Q-learning；接口预留可换 DNN）。

POMDP 构造
----------
::

    状态 s = (r 档位, 可用性 a, 队列四分位, 算力档)   —— 4×2×4×3 = 96 个
    动作 a = (通道指派 x ∈{0,1}, 任务保真度档 φ_t ∈ {0,.25,.5,.75,1})
    奖励 r = Σ w_k v_k(φ)  （可行时）；不可行时罚 −λ

约束处理：C1/C2 以 φ_c/φ_s 下界硬编码（与 Lyapunov 一致），故智能体只学
"通道 + 尽力而为业务保真度"这一小动作空间——这正是 POMDP 的可解之处。

**实现说明（如实标注）**：本环境无 PyTorch/深度强化学习框架，故用
**表格型 Q-learning** 实现该 POMDP；排期明确 DRL 为"对比增强而非主算法"。
`QLearningAgent` 的接口（`act`/`update`）与价值函数近似解耦，
后续可替换为 DQN 而无需改动环境与评测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from uavsc.onboard.allocator import LyapunovConfig, make_arrivals, run_lyapunov
from uavsc.shared.formulation import CLASSES, Decision, OptParams, evaluate

__all__ = [
    "ACTIONS",
    "PHI_T_LEVELS",
    "POMDPConfig",
    "QLearningAgent",
    "R_TIERS",
    "TOPS_TIERS",
    "run_drl",
]

R_TIERS = (400.0, 600.0, 1200.0, 2400.0)
TOPS_TIERS = (1.0, 1.5, 2.0)
PHI_T_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
#: 动作 = 通道指派 × 任务保真度档
ACTIONS = [(bd, pt) for bd in (0, 1) for pt in PHI_T_LEVELS]


@dataclass
class POMDPConfig:
    episodes: int = 400
    alpha: float = 0.15
    gamma: float = 0.9
    eps_start: float = 1.0
    eps_end: float = 0.05
    infeasible_penalty: float = 1.0
    slots_per_episode: int = 600


class QLearningAgent:
    """表格型 Q-learning 智能体。"""

    def __init__(self, cfg: POMDPConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.Q: dict[tuple, np.ndarray] = {}
        self.rng = np.random.default_rng(seed)

    def q(self, state: tuple) -> np.ndarray:
        if state not in self.Q:
            self.Q[state] = np.zeros(len(ACTIONS))
        return self.Q[state]

    def act(self, state: tuple, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(0, len(ACTIONS)))
        return int(np.argmax(self.q(state)))

    def update(self, s: tuple, a: int, r: float, s2: tuple) -> None:
        q = self.q(s)
        q[a] += self.cfg.alpha * (r + self.cfg.gamma * float(np.max(self.q(s2)))
                                  - q[a])


def _state(p: OptParams, r_bps: float, available: bool, queue_bits: float,
           tops: float) -> tuple:
    # 延迟导入：避免 ground.library ↔ onboard.allocator 的模块级循环依赖
    from uavsc.ground.library import queue_level_of

    ri = int(np.argmin([abs(x - r_bps) for x in R_TIERS]))
    ti = int(np.argmin([abs(x - tops) for x in TOPS_TIERS]))
    ql = queue_level_of(queue_bits, p.slot_s * 2000.0)
    return (ri, int(bool(available)), ql, ti)


def _reward(p: OptParams, action: int, r_bps: float, available: bool,
            tops: float, cfg: POMDPConfig) -> tuple[float, bool, dict]:
    bd, phi_t = ACTIONS[action]
    phi = {"c": p.classes["c"].phi_min, "s": p.classes["s"].phi_min,
           "t": float(phi_t)}
    dec = Decision(phi=phi, use_beidou=bool(bd))
    res = evaluate(p, dec, r_bps, available, tops, p.slot_s)
    if res.feasible:
        return res.objective, True, phi
    return res.objective - cfg.infeasible_penalty, False, phi


def run_drl(params: OptParams, link: dict, traffic_path: Path | str,
            cfg: POMDPConfig | None = None, seed: int = 0,
            compute_tops: float = 1.5) -> dict:
    """训练 POMDP 基线，并与 Lyapunov 在同一场景对比。"""
    cfg = cfg or POMDPConfig()
    t_link = np.asarray(link["t_s"])
    avail = np.asarray(link["available"], dtype=bool)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    slot = params.slot_s
    n = cfg.slots_per_episode
    arrivals = make_arrivals(traffic_path, float(t_link[-1]), slot, seed)

    agent = QLearningAgent(cfg, seed=seed)
    rewards_hist = []
    for ep in range(cfg.episodes):
        eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * ep / max(
            cfg.episodes - 1, 1)
        q = {k: 0.0 for k in CLASSES}
        total = 0.0
        for i in range(n):
            t = i * slot
            j = int(np.searchsorted(t_link, t, side="right")) - 1
            j = max(0, min(j, t_link.size - 1))
            a, r = bool(avail[j]), float(rate[j])
            for k in CLASSES:
                q[k] += float(arrivals[k][i])
            s = _state(params, r, a, sum(q.values()), compute_tops)
            act = agent.act(s, eps)
            rew, feasible, _phi = _reward(params, act, r, a, compute_tops, cfg)
            if feasible:
                bd, phi_t = ACTIONS[act]
                # 粗略服务量：按 φ 比例清空队列
                for k in CLASSES:
                    q[k] = max(0.0, q[k] * (1.0 - 0.3))
            s2 = _state(params, r, a, sum(q.values()), compute_tops)
            agent.update(s, act, rew, s2)
            total += rew
        rewards_hist.append(total / n)

    # 评估（贪心）并与 Lyapunov 对比
    eval_hist = _greedy_eval(params, link, arrivals, agent, compute_tops, n)
    lya = run_lyapunov(params, link, traffic_path,
                       LyapunovConfig(slot_s=slot), seed=seed,
                       compute_tops=compute_tops)
    return {
        "rewards_hist": rewards_hist,
        "converged_episode": _converge_episode(rewards_hist),
        "final_reward": float(np.mean(rewards_hist[-20:])),
        "eval_mean_objective": float(np.mean(eval_hist["obj"])),
        "eval_feasible_frac": float(np.mean(eval_hist["feasible"])),
        "lyapunov_mean_objective": lya["mean_objective"],
        "lyapunov_feasible_frac": lya["feasible_frac"],
        "lyapunov_solve_ms_mean": lya["solve_ms_mean"],
        "n_states": len(agent.Q),
        "n_actions": len(ACTIONS),
        "agent": agent,
    }


def _greedy_eval(params, link, arrivals, agent, tops, n) -> dict:
    t_link = np.asarray(link["t_s"])
    avail = np.asarray(link["available"], dtype=bool)
    rate = np.asarray(link["rate_bps"], dtype=np.float64)
    slot = params.slot_s
    q = {k: 0.0 for k in CLASSES}
    obj = []
    feasible_hist = []
    for i in range(n):
        t = i * slot
        j = int(np.searchsorted(t_link, t, side="right")) - 1
        j = max(0, min(j, t_link.size - 1))
        a, r = bool(avail[j]), float(rate[j])
        for k in CLASSES:
            q[k] += float(arrivals[k][i])
        s = _state(params, r, a, sum(q.values()), tops)
        act = int(np.argmax(agent.q(s)))
        rew, feasible, _ = _reward(params, act, r, a, tops,
                                   POMDPConfig())
        obj.append(rew if feasible else 0.0)
        feasible_hist.append(feasible)
        if feasible:
            for k in CLASSES:
                q[k] = max(0.0, q[k] * 0.7)
    return {"obj": obj, "feasible": feasible_hist}


def _converge_episode(hist: list[float]) -> int:
    if not hist:
        return 0
    arr = np.array(hist)
    tail = arr[-20:].mean()
    for i in range(len(arr)):
        if abs(arr[i:min(i + 20, len(arr))].mean() - tail) < 0.02:
            return i
    return len(arr)
