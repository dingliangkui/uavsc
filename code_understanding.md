# uavsc 代码理解笔记（任务中间结果）
日期：2026-12-15

## 项目定位
- uavsc = 面向低空监管的无人机极窄带语义通信仿真平台（博士课题两月仿真验证专项）
- 全部结论在纯仿真 + SITL-lite 层面闭环；346 项单元测试全绿；W1–W8 排期收官，M1/M2/M3 达成
- 论文一初稿 = 语义保真度度量方向；论文二初稿 = 双窄带通道保障型联合资源分配（本任务对象）

## 与论文二初稿的对应关系（关键）
1. 问题建模（第 3 节）← src/uavsc/shared/formulation.py（C1–C7、符号表、BeidouQuota 令牌桶、project_feasible 投影）
2. 离线分层求解（4.2）← ground/hierarchical.py（外层枚举 n_B∈{0,1}，内层 SLSQP 连续凸子问题；联合网格对照 joint_solve 40 级×3 类=64000 点）
3. Lyapunov 在线分配（4.3）← onboard/allocator.py（drift-plus-penalty；单步 max ΣQ_k·b_k + V·Σw_k·v_k；SLSQP + project_feasible；run_lyapunov 支持 capacity_model=integral/binary 与 beidou 令牌桶）
4. 五组对照（5.2）← experiment/arms.py（ARMS a/b/c/d1/d2；SUPPLEMENTARY b_lyap；EXTRA e/f；BEIDOU g1；同内核只换决策规则）
5. 表 A1 复现清单 ← scripts/w7_run.py（对照）、w7_extra.py（三臂）、w9_beidou.py（北斗开关）、w6_run.py（收敛）、w9_figs.py（图）

## 代码中的关键细节（论文已有/须核实）
- C7 窗口配额：BeidouQuota 用令牌桶等价（refill=1/60 每时隙，上限 1），论文 3.3 节 C7 的窗口性解释与代码一致 ✅
- 北斗承载量按实际缺口计（eidou_capacity_bits 的 min(frame_bits, demand)），论文 4.4/5.2"平均 98 bit/帧"与代码一致 ✅
- 容量积分口径：_slot_capacity（20 ms 采样积分），论文 5.1"两点口径声明"与代码一致 ✅
- (b) 不是稻草人：	une_theta 用 offline_budget_evals=96 调优 ✅
- (e) 罚函数版 λ=1000、(f) 注水：EXTRA_ARMS ✅
- 交互项公式：语义主效应 [(a−d2)+(d1−c)]/2，分配主效应 [(a−d1)+(d2−c)]/2，交互 (a−d1)−(d2−c) ✅

## 已发现的论文-代码差异（须处理）
见 paper2_work\issues_found.md