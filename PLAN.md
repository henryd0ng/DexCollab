# DexCollab 项目详细规划（SI252 Reinforcement Learning）

> **项目简称**：`DexCollab`  
> **完整题目**：*DexCollab: Role-Aware Finger-Level Policy Networks vs. Monolithic Policies for Concurrent Dexterous Manipulation*  
> **中文题目**：*DexCollab：面向并发灵巧操作的角色感知手指级小策略协作网络与单一大策略对比研究*  
> **课程要求**：SI252 Reinforcement Learning — Networked Model Collaboration  
> **关键截止时间**：
> - **Project Proposal（题目 + 成员名单）**：**2026-12-13 22:59**
> - **Final Submission（代码 + 书面报告 + 10–20 页 Slides）**：**2027-01-10 22:59**

---

## 1. 研究问题与课程契合点

### 1.1 核心问题
对应 SI252 课程项目的核心命题：
> 给定一个由**算力受限的异构小模型**构成、且**模型间通信存在显式代价约束**的协作网络，**在什么条件下**，该网络能在**多个性能指标**上超越**单个大模型**？

我们将这一命题具象化到具身灵巧手操控（Dexterous Manipulation）中的一个真实痛点——**单手并发多任务操控（Concurrent Multi-Task Manipulation）**，灵感源自 *DexCompose*（手指级动作所有权与角色分工组合）与 *Behavior Foundation Models (BFM)* 的路线之争：

- **任务场景**：单只多指灵巧手需要**同时**完成两类异构子任务：
  1. **保持型任务 $g_1$（Holding / Stabilization）**：稳定抓持并维持某物体（如不同质量/摩擦/形状的物体，共 $K_1$ 个变体）不滑落；
  2. **操作型任务 $g_2$（Downstream Action）**：利用释放出的空闲手指完成同步交互（如按压不同位置的开关、拨动滑块或触碰目标点，共 $K_2$ 个变体）。

### 1.2 对比双方定义
- **单一大模型（Monolithic Dexterous Policy / BFM Proxy）** $\pi_{\text{mono}}(a \mid s, g_1, g_2)$：
  - 单一大容量神经网络，输入全局状态与联合任务目标，直接输出全部 $M$ 根手指的联合动作；
  - 优点：天然捕获全手所有手指间的强力学耦合，无内部通信成本；
  - 痛点：面对 $K_1 \times K_2$ 种任务组合存在**组合泛化（OOD）瓶颈**与多任务梯度冲突，且单步推理 FLOPs / 延迟高。
- **异构小策略协作网络（`DexCollab` Role-Aware Policy Network）**：
  - 由 **3 类轻量专才小模型** 协同工作（每个子模型满足单模型算力预算 $C(\pi_k) \le C_{\text{small}} \ll C_{\text{large}}$）：
    1. **角色分配/所有权协调器** $\pi_{\text{role}}$：输出手指级角色掩码 $m_t \in \{0,1\}^M$，决定哪些手指归“抓握保持组”，哪些手指释放给“操作执行组”；
    2. **抓握稳定小策略** $\pi_{\text{hold}}$（+ 有界残差稳定器）：仅读取抓握相关局部观测，控制保持组手指；
    3. **下游操作小策略** $\pi_{\text{act}}$：仅读取操作相关局部观测，控制释放出的自由手指子空间；
  - **受限通信信道**：默认情况下 $\pi_{\text{hold}}$ 与 $\pi_{\text{act}}$ 各自独立运行（零通信）；由轻量事件触发门控 $\pi_{\text{comm}}$ 决定是否在当前步 $t$ 交换跨组耦合信息（如滑移趋势、反作用力意图）或动态调整角色掩码，每次通信产生显式成本 $c_{\text{comm}}$。

---

## 2. 数学建模（Factored MDP + Event-Triggered CMDP）

### 2.1 状态、因子化动作与角色掩码
- **状态空间**：$s_t = (s_t^{\text{hold}}, s_t^{\text{act}}, s_t^{\text{shared}}) \in \mathcal{S}$，包含抓握局部状态、操作局部状态与跨组耦合状态（如手掌微震、物体滑移速度）。
- **因子化动作空间**：$\mathcal{A} = \mathcal{A}_1 \times \dots \times \mathcal{A}_M$，对应 $M$ 根手指（或手指子群）。
- **手指级角色掩码（Action Ownership Mask）**：$m_t \in \{0, 1\}^M$。联合动作由两个小策略按角色掩码组合：
  $$a_t = m_t \odot a_t^{\text{hold}} + (1 - m_t) \odot a_t^{\text{act}}$$

### 2.2 通信动作与局部信息流
- 通信触发决策 $u_t \in \{0, 1\}$：
  - $u_t = 0$（静默模式）：$\pi_{\text{hold}}$ 仅观察 $o_t^{\text{hold}}$，$\pi_{\text{act}}$ 仅观察 $o_t^{\text{act}}$，通信代价为 $0$；
  - $u_t = 1$（协作通信）：交换压缩后的跨组信息 $z_t$（例如操作组施加的力矩方向 / 保持组的滑移预警）或更新 $m_t$，产生通信代价 $c(u_t) = c_{\text{comm}} \cdot u_t$。

### 2.3 约束马尔可夫决策过程（CMDP）形式化
在单模型算力上限 $C(\pi_k) \le C_{\text{small}}$ 与期望通信预算 $B_{\text{comm}}$ 约束下，最大化联合任务折扣回报：
$$\max_{\theta} \; J_R(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=0}^{T} \gamma^t \Big(w_1 R_{\text{hold}}(s_t, a_t; g_1) + w_2 R_{\text{act}}(s_t, a_t; g_2)\Big)\right]$$
$$\text{s.t.} \quad J_C(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=0}^{T} \gamma^t c(u_t)\right] \le B_{\text{comm}}$$

### 2.4 求解方法（课程 RL 核心方法）
- 采用 **Lagrangian Relaxation（拉格朗日对偶）** 将 CMDP 转化为无约束鞍点问题：
  $$\min_{\lambda \ge 0} \max_{\theta} \; \mathcal{L}(\theta, \lambda) = J_R(\theta) - \lambda \big(J_C(\theta) - B_{\text{comm}}\big)$$
- 底层策略优化使用 **PPO / SAC**（无需训练世界模型，复现稳定、调参可控）：
  - **两阶段训练（借鉴 DexCompose 复用思想）**：
    1. *Stage 1*：在单任务下预训练轻量专才小策略 $\pi_{\text{hold}}$（针对 $K_1$ 个保持变体）与 $\pi_{\text{act}}$（针对 $K_2$ 个操作变体）；
    2. *Stage 2*：冻结主干或微调轻量残差层，用 **Lagrangian PPO/SAC** 训练角色掩码/残差适配器与事件触发通信门控 $\pi_{\text{comm}}$。

---

## 3. 理论分析路线图（Theory Section Blueprint）

目标：用清晰、严谨且篇幅适中的数学推导（基于 **Performance Difference Lemma** + **Lipschitz 动力学假设** + **统计泛化误差分解**），正面回答“小模型网络在什么条件下赢、在什么条件下输”。

### 3.1 关键物理参数定义
1. **跨角色物理耦合强度 $\epsilon \ge 0$**：衡量当保持组与操作组不通信时，操作组动作变化对保持组状态转移分布造成的总变差（TV）距离上界：
   $$\sup_{s, a^{\text{hold}}, a^{\text{act}}, \bar{a}^{\text{act}}} \big\| P_{\text{hold}}(\cdot \mid s, a^{\text{hold}}, a^{\text{act}}) - P_{\text{hold}}(\cdot \mid s, a^{\text{hold}}, \bar{a}^{\text{act}}) \big\|_{\mathrm{TV}} \le \epsilon$$
2. **任务组合复杂度**：$K_1$ 个保持变体与 $K_2$ 个操作变体构成 $K_1 K_2$ 种并发组合；训练预算为 $D$ 条轨迹。
3. **推理延迟差**：单一大模型推理时间 $\Delta t_{\text{large}} > \Delta t_{\text{small}}$，动力学 Lipschitz 常数为 $L_f$。

### 3.2 待证核心命题（2 个命题，详见 `docs/theory_notes.md`）
- **Proposition 1（模块化误差分解界）**：
  - 若协作网络的期望通信触发率为 $p \in [0, 1]$，则在弱耦合与有界奖励 $R_{\max}$ 下，因缺失跨组信息造成的次优性差距满足：
    $$V^* - V^{\pi_{\text{net}}} \le \mathcal{E}_{\text{approx}}(K_1 + K_2, D) + \frac{2 \gamma R_{\max}}{(1-\gamma)^2} (1 - p) \epsilon + \mathcal{E}_{\text{lat}}(\Delta t_{\text{small}})$$
  - 而单一大模型虽然没有解耦误差（$\epsilon$ 项为 $0$），但在联合任务空间面临乘性组合复杂度与高推理延迟惩罚：
    $$V^* - V^{\pi_{\text{mono}}} \gtrsim \mathcal{E}_{\text{approx}}(K_1 K_2, D) + \mathcal{E}_{\text{lat}}(\Delta t_{\text{large}})$$
- **Proposition 2（胜出相变边界条件 / Phase Transition Theorem）**：
  - 定义包含通信代价的综合效用 $U(\pi) = J_R(\pi) - \lambda_{\text{comm}} J_C(\pi)$。给出临界耦合阈值 $\epsilon^*$ 与临界通信成本 $c^*$，证明：
    - 当 **组合多样性 $K_1 K_2$ 较高**、**手指物理耦合 $\epsilon < \epsilon^*$**（存在可释放的冗余手指）、且 **单次通信成本 $c_{\text{comm}} < c^*$** 时，`DexCollab` 在联合回报、样本效率、OOD 组合泛化与推理延迟上严格支配单一大模型；
    - 反之，当 **全手强耦合（$\epsilon > \epsilon^*$）** 或 **通信代价过高（$c_{\text{comm}} > c^*$）** 时，单一大模型胜出。

---

## 4. 仿真实验设计（双层验证架构）

为了兼顾**理论验证的精确性**与**灵巧手场景的真实性**，同时确保在单张 **RTX 5060 Ti (16GB)** 上 6 周内稳健完成，实验分为两层：

### Layer 1：可控参数化多指耦合仿真（`src/dexcollab/envs/coupled_fingers.py`）
- **定位**：验证 Proposition 1 & 2，精准绘制相变图与 Pareto 前沿（运行极快，便于大规模网格扫描）。
- **环境机制**：
  - 模拟 $M=5$ 根可控手指（连续关节/施力控制）的并发物理系统：
    - 保持子任务：夹持一个受随机外扰的弹性物体（$K_1$ 种质量/刚度/目标姿态），保持位姿不越界；
    - 操作子任务：控制自由手指精准追踪/按压移动目标点（$K_2$ 种目标位置/力轨迹）；
    - **显式物理耦合旋钮 $\epsilon$**：操作手指的加速度/接触力按耦合矩阵 $W(\epsilon)$ 反向传递到手掌底座与抓持物体上，直接模拟真实手掌的力学串扰。
- **核心实验（扫参数网格）**：
  1. **2D 相变热力图**：横轴为物理耦合强度 $\epsilon \in [0, 1]$，纵轴为通信成本 $c_{\text{comm}}$（或预算 $B_{\text{comm}}$），颜色表示 `DexCollab` 与 `Monolithic` 的性能差，直接叠加理论边界曲线；
  2. **组合泛化曲线**：固定总样本预算，改变 $K_1 \times K_2$，比较 In-Distribution 与 **OOD 未见组合** 的成功率；
  3. **延迟鲁棒性测试**：模拟大模型低频控制（如 $10\text{ Hz}$）vs. 小模型网络高频控制（如 $50\text{ Hz}$）。

### Layer 2：MuJoCo 真实灵巧手并发双任务仿真（`src/dexcollab/envs/concurrent_hand.py`）
- **定位**：在真实高维灵巧手物理引擎上展示方法有效性，产出高质量演示帧图与多维对比表。
- **环境机制**：基于 **MuJoCo**（选用开源轻量五指灵巧手模型，如 ShadowHand / Allegro / Leap Hand XML）：
  - *Task 1*：使用部分手指稳定抓持不同尺寸/质量的物体（如球体、圆柱、方块）；
  - *Task 2*：在不掉落物体的前提下，用释放出的空闲手指（如食指/拇指或小指）去触碰/按下空间中的指定按钮或目标区域。
- **对比的 4 个 Baseline**：
  1. `Monolithic-Large`：大参数量单体策略（全局观测、联合动作，模拟单一 BFM）；
  2. `Modular-ZeroComm`：分工小策略，完全禁止跨组通信（展示物理耦合导致掉物）；
  3. `Modular-AlwaysComm`：分工小策略，每步强制通信（通信开销上限对照）；
  4. `DexCollab (Ours)`：角色感知掩码 + 轻量残差 + Lagrangian CMDP 事件触发稀疏通信。
- **多维性能评估指标（4 大维度）**：
  1. **任务成功率**（Hold 成功率、Act 成功率、**双任务联合成功率**，分 ID 与 OOD 组合）；
  2. **推理算力与延迟**（单步 FLOPs、参数量、端到端控制延迟 ms / 最高控制频率 Hz）；
  3. **训练样本效率**（达到目标成功率所需的环境交互步数 / 墙钟训练时间）；
  4. **通信开销**（平均每 Episode 通信触发率与总通信成本）。
- **核心消融实验**：
  - 固定手工手指掩码 vs. 自适应角色掩码（Role-Aware Ownership）；
  - 固定周期通信 vs. 事件触发 CMDP 通信（展示在发生外力扰动/滑移瞬间通信自动激活的时序曲线）。

---

## 5. 硬件、软件环境与仓库结构

### 5.1 本地计算环境（已核验）
- **GPU**：NVIDIA GeForce RTX 5060 Ti（16 GB VRAM）——运行 MuJoCo + PyTorch PPO/SAC 与参数网格扫描非常充裕。
- **环境管理**：使用本地已安装的 `uv` 管理独立虚拟环境（Python >= 3.10），依赖声明在 `pyproject.toml`。

### 5.2 仓库目录结构（`project/DexCollab/`）
```text
DexCollab/
├── README.md                    # 项目简介、安装与运行命令
├── PLAN.md                      # 本文档：完整研究规划、理论路线与排期
├── pyproject.toml               # uv 依赖与打包配置
├── .gitignore                   # 忽略缓存、日志、权重与 LaTeX 临时文件
├── configs/                     # 所有环境与实验的 YAML 配置文件
│   ├── env_coupled.yaml         # Layer 1 可控耦合多指环境参数
│   ├── env_dexhand.yaml         # Layer 2 MuJoCo 灵巧手环境参数
│   └── exp_baselines.yaml       # 4 个 Baseline 的网络规模、算力与通信预算
├── src/dexcollab/               # 核心源码包
│   ├── envs/                    # Layer 1 & Layer 2 仿真环境
│   ├── models/                  # Monolithic、Specialist、Coordinator、Network 封装
│   ├── algos/                   # PPO/SAC 与 Lagrangian CMDP 训练器
│   └── utils/                   # 多维指标统计、FLOPs/延迟测速、相变图与 Pareto 绘图
├── scripts/                     # 一键训练、网格扫描与评估脚本
├── tests/                       # 环境动力学、掩码逻辑与通信计费单元测试
├── docs/                        # Proposal、理论证明手稿、最终报告与 Slides
│   ├── proposal.md              # 12/13 Proposal 提交草稿
│   ├── theory_notes.md          # Proposition 1 & 2 完整推导
│   ├── report/                  # 最终书面报告源文件
│   └── slides/                  # 10–20 页最终汇报 Slides
├── results/                     # 实验原始日志与输出高清图表
│   ├── figures/
│   └── logs/
└── notebooks/                   # 结果分析与可视化探索 Notebook
```

---

## 6. 六周里程碑执行计划（2026-12-01 → 2027-01-10）

| 周次 | 日期 | 核心目标 | 关键交付物 / 检查点 |
| :--- | :--- | :--- | :--- |
| **Week 1** | 12/01 – 12/07 | 环境配置、理论建模定稿、Layer 1 雏形 | - [ ] `uv sync` 装好 PyTorch + MuJoCo + Gymnasium<br>- [ ] 完成 `docs/theory_notes.md` 中 Proposition 1 & 2 完整推导<br>- [ ] 写完 `coupled_fingers.py` 并通过单元测试 |
| **Week 2** | 12/08 – 12/13 | **提交 Proposal**；跑通 Layer 1 基础对比 | - [ ] **【DDL 1：12/13 22:59】提交 Proposal（题目 + 成员名单）**<br>- [ ] 跑通 `Monolithic-Large` 与 `Modular-ZeroComm / AlwaysComm` |
| **Week 3** | 12/14 – 12/20 | 实现 Lagrangian CMDP；画出核心相变图 | - [ ] 完成 `lagrangian_cmdp.py` 与事件触发通信门控<br>- [ ] 完成 $(\epsilon, c_{\text{comm}}, K_1 \times K_2)$ 网格扫描<br>- [ ] 产出 **2D 相变热力图 + Pareto 前沿图**（验证理论边界） |
| **Week 4** | 12/21 – 12/27 | 搭建并跑通 Layer 2 真实灵巧手仿真 | - [ ] 完成 `concurrent_hand.py`（MuJoCo 并发双任务）<br>- [ ] 跑完 4 个 Baseline 在 ID 与 OOD 组合上的定量对比与测速 |
| **Week 5** | 12/28 – 01/03 | 消融实验、可视化与报告初稿 | - [ ] 补齐角色掩码与事件触发通信时序消融图<br>- [ ] 录制/截取 MuJoCo 灵巧手并发任务定性帧图<br>- [ ] 完成书面报告主干（Intro / Method / Theory / Exp） |
| **Week 6** | 01/04 – 01/10 | 报告精修、制作 Slides、代码清理与提交 | - [ ] 完成最终书面报告与 **10–20 页 Slides**（写清成员分工）<br>- [ ] 清理仓库、复现一键运行脚本<br>- [ ] **【DDL 2：01/10 22:59】提交代码 + 报告 + Slides** |

---

## 7. 风险控制与兜底策略

1. **Layer 2 灵巧手奖励函数难调的风险**：
   - *对策*：Layer 1 优先在 Week 3 前完全跑通并锁死所有理论验证图表；Layer 2 选用成熟的 MuJoCo 灵巧手 XML（如 ShadowHand / Allegro）并采用清晰的“抓持稳定 + 指尖触碰目标点”密集奖励，必要时先固定手腕基座、专注手指级并发控制，避免 6-DoF 臂手全身联动拖慢进度。
2. **单一大模型对比公平性问题**：
   - *对策*：严格记录每个模型的参数量、单步 FLOPs 与壁钟推理延迟；对比时同时给出“相同环境交互步数（样本效率）”与“相同总训练算力（FLOPs 预算）”两条曲线，让结论无可挑剔。
3. **理论与实验脱节的风险**：
   - *对策*：在 Layer 1 环境中直接用代码精确估计经验耦合参数 $\hat{\epsilon}$ 与延迟系数，把理论公式算出的边界线直接画在实验热力图上做对齐检验。
