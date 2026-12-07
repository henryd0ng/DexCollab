# DexCollab 项目详细规划（Route B — 第一性原理版）

> **项目简称**：`DexCollab`  
> **英文题目**：*DexCollab: Communication Topology, Implicit Contact Channels, and Fault Tolerance in Decentralized Multi-Finger Control*  
> **中文题目**：*DexCollab：24-DoF 灵巧手分散式多指协作中的通信拓扑、隐式接触通道与容错性研究*  
> **课程要求**：SI252 Reinforcement Learning — Networked Model Collaboration  
> **关键截止时间**：
> - **Project Proposal（题目 + 成员名单）**：**2026-12-13 22:59**
> - **Final Submission（代码 + 书面报告 + 10–20 页 Slides）**：**2027-01-10 22:59**
>
> *历史说明：此前在简化 1D 弹簧环境上的 Layer 1 探索已完整归档于本地分支 `codex/m0-m3`，当前 `main` 分支全面切换至基于行业标准 MuJoCo 24-DoF Shadow Dexterous Hand 的第一性原理方案（Route B）。*

---

## 1. 第一性原理立意与核心研究问题

### 1.1 为什么按“解剖学多指节点”拆分才是第一性原理？
对应 SI252 课程核心命题：
> 给定一个由**算力受限的异构小模型**构成、且**模型间通信存在显式代价约束**的协作网络，**在什么条件下**，该网络能在**多个性能指标**上超越（或逼近）**单个大模型**？

灵巧手天然是一个**由物理运动学树、局部触觉传感与物体接触耦合共同构成的分布式动力学系统**。因此，我们不按人为任务标签硬切模型，也不造玩具假手，而是直接在行业公认的 **24-DoF Shadow Dexterous Hand**（`gymnasium-robotics` 官方 MuJoCo 模型，20 个驱动执行器 + 92 个原生触觉传感器，官方 **25 Hz** 控制频率）上，将其按解剖学与力学角色自然拆分为 **6 个物理异构小模型节点**：

| 节点 ID | 异构智能体 | 驱动执行器数 | 局部本体感觉 + 触觉传感范围 | 解剖学与力学角色 |
| :---: | :--- | :---: | :--- | :--- |
| **0** | **Thumb（拇指）** | **5** | 拇指关节位置/速度 + 拇指指节触觉 | 对掌核心枢纽（Opposition Anchor） |
| **1** | **FF（食指）** | **3** | 食指关节（含远端腱耦合）+ 食指触觉 | 精密对捏与拨动 |
| **2** | **MF（中指）** | **3** | 中指关节 + 中指触觉 | 主力旋转步态 |
| **3** | **RF（无名指）** | **3** | 无名指关节 + 无名指触觉 | 辅助承托与转矩平衡 |
| **4** | **LF（小指）** | **4** | 小指关节（含掌骨外展）+ 小指触觉 | 边缘防滑兜底 |
| **5** | **Palm-Wrist Hub（掌腕枢纽）** | **2** | 手腕 2 轴关节 + 掌心原生触觉传感器 | 全局基座姿态与掌心支撑 |
| **合计** | **6 异构节点** | **20** | 严格覆盖全部 24 关节与 92 路触觉（零重叠） | 完整商业级灵巧手 |

### 1.2 坦诚的科学前提（信息论上界原则）
- **核心前提**：在同等观测与充分训练下，集中式全观测单一大模型在表达能力上是**信息论上界（Data-Processing Inequality）**。
- **绝不走捷径**：绝不人为给大模型降频，绝不人为捏造 100 ms 传感延迟，所有方法在完全相同的官方 25 Hz MuJoCo 物理与传感器条件下公平竞技。
- **真正要探索的科学问题**：在一个通过物体接触物理耦合的多指系统里：
  1. 分散式小模型网络**最少需要怎样的显式通信拓扑与带宽**，才能逼近全连接大脑？
  2. **物体本身通过接触力与触觉传感传递了多少隐式信息（Stigmergy）**？
  3. 在哪些现实性能维度上（**样本效率、执行器/传感器单点故障容错性、成功率-通信带宽帕累托前沿、单节点参数/算力预算**），分散式异构小模型网络能真正优于单一大模型？

### 1.3 三条可证伪的科学假设（Falsifiable Hypotheses）
- **H1（拓扑效率与中心节点假说）**：在手内旋转任务（如 `BlockRotateZ`）中，仅含 **5 条边**的星型拓扑（`Thumb-Star` / `Palm-Hub-Star`）能够以 **1/3 的通信带宽**逼近 15 边全连接上界（`Full-Graph-GNN`），并显著优于同为 5 条边的低连通度链式拓扑（`Adjacent-Chain`）。
- **H2（物理接触作为隐式通信通道假说）**：当全员共享物体位姿与目标时（Regime S），`No-Comm`（0 条显式通信边）通过物体接触与局部触觉传感就能缩小与 `Full-Graph` 的大部分差距；而当切换到**仅掌腕枢纽可见物体与目标（Regime H）**或遮蔽触觉传感器时，显式通信的价值会急剧拉开。
- **H3（单点故障容错优势假说）**：在训练期未见过的**零样本部署故障**下（如锁定/失灵一根非拇指执行器，或对单指触觉注入强噪声/断联），分散式稀疏图策略的性能退化显著平缓于 `Monolithic-MLP`（因为全局全连接输入会把局部异常传播并污染全手特征，而局部图结构天然截断故障传播半径）。

---

## 2. 数学建模（Networked Dec-POMDP over Communication Graph $G$）

### 2.1 图结构多智能体建模
将 6 智能体灵巧手控制形式化为带通信图约束的网络化分散部分可观测马尔可夫决策过程（**Networked Dec-POMDP**）：
$$\mathcal{M}(G) = \big(\mathcal{V}, E, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{V}}, \{\mathcal{O}_i\}_{i \in \mathcal{V}}, P, R, \mathcal{G}_{\text{goal}}, \gamma\big)$$
- **节点集** $\mathcal{V} = \{0, 1, 2, 3, 4, 5\}$（6 个异构部位），联合动作 $\mathbf{a}_t = (a_{t,0}, \dots, a_{t,5}) \in \mathbb{R}^{20}$。
- **无向通信图** $G = (\mathcal{V}, E)$，节点 $i$ 的邻居集合为 $\mathcal{N}_G(i) = \{j : (i, j) \in E\}$。
- **两种信息可见性体制（剥离显式通信 vs 隐式接触通道）**：
  - **Regime S（Shared Goal/Object）**：$o_{t,i} = (q_{t,i}, \dot{q}_{t,i}, \tau_{t,i}^{\text{touch}}, x_t^{\text{obj}}, g)$；
  - **Regime H（Hub-Only Global Vision）**：仅掌腕枢纽 $i=5$ 可观测 $(x_t^{\text{obj}}, g)$；五指节点 $i \in \{0,\dots,4\}$ 仅观测局部关节与局部触觉 $o_{t,i} = (q_{t,i}, \dot{q}_{t,i}, \tau_{t,i}^{\text{touch}})$，必须依赖图通信获取任务意图。
- **受限消息传递与显式带宽成本**：
  - 每个节点先用轻量本地编码器生成隐状态 $h_{t,i} = f_i^{\text{enc}}(o_{t,i})$，再沿图边发送固定维度 $d_{\text{msg}}$ 的消息 $m_{t, j \to i} = f_{j}^{\text{msg}}(h_{t,j})$，聚合后由本地策略头输出动作：
    $$a_{t,i} = \pi_i\Big(h_{t,i},\; \mathrm{Agg}_{j \in \mathcal{N}_G(i)}\big(m_{t, j \to i}\big)\Big)$$
  - **真实带宽成本（不靠手调抽象罚项）**：每控制步显式传输标量数（或比特数）：
    $$B_{\text{bw}}(G) = \sum_{(i,j) \in E} 2 \cdot d_{\text{msg}} \cdot p_{ij}$$
    （静态图下 $p_{ij}=1$；若扩展到可学习门控则 $p_{ij} \in [0,1]$ 为实际触发频率，此时直接构成 **Constrained MDP / 带带宽约束的图优化**）。

### 2.2 算法架构：CTDE Off-Policy **SAC + HER**（或 TD3 + HER）
- 为什么选用 **CTDE（集中训练、分散执行）+ SAC + HER（Hindsight Experience Replay）**？
  1. `gymnasium-robotics` 的 Shadow Hand 任务均为 `GoalEnv`，高维 20-DoF 手内旋转用 on-policy PPO/MAPPO 样本效率极低；**Off-Policy SAC/TD3 + HER** 是该基准公认的高成功率标配算法。
  2. **集中训练（CT）**：训练期 Critic $Q_\phi(s_{\text{global}}, \mathbf{a}_t, g)$ 可见全局状态与联合动作，高效解决 6 指间的信用分配（credit assignment）问题。
  3. **严格分散执行（DE）**：部署期完全丢弃 Critic，6 个异构小 Actor 严格仅凭局部观测与图 $G$ 允许的邻居消息输出各自关节控制指令（由 PyTorch 零梯度单元测试铁血守护，绝无跨节点信息泄露）。
  4. **统一公平预算**：`Monolithic-MLP`、`Full-Graph-GNN` 与各稀疏拓扑网络均使用完全相同的 SAC+HER 优化器、完全相同的 Replay Buffer 大小、完全相同的环境交互步数与官方 25 Hz 物理引擎。

---

## 3. 理论分析蓝图（详见 `docs/theory_notes.md`）

目标：给出 2 个简洁、严格、直接对应 **H1 / H2 / H3** 的数学命题（不需要过度堆砌无法落地的复杂界）：

1. **Proposition 1（通信图缺失边的值损失与隐式接触通道界 — 对应 H1 & H2）**：
   - 利用 **Performance Difference Lemma** 与 **Pinsker / 条件互信息不等式**，刻画图 $G$ 相对于全连接图 $K_6$ 的最优值差距：
     $$V^*(K_6) - V^*(G) \le \frac{2\gamma R_{\max}}{(1-\gamma)^2} \sum_{i \in \mathcal{V}} \sqrt{\frac{1}{2}\, I\!\left(\mathbf{a}_{-i}^*;\; \mathbf{o}_{-\mathcal{N}_G(i)} \;\middle|\; o_i,\, \mathbf{m}_{\mathcal{N}_G(i)}\right)}$$
   - **物理洞见**：
     - 当物体通过接触力把其他手指的影响编码进节点 $i$ 的局部触觉 $\tau_i^{\text{touch}}$ 和物体位姿 $x^{\text{obj}}$ 中时，条件互信息 $I(\cdot \mid o_i)$ 天然减小——从信息论层面形式化了**“物体作为隐式通信通道（H2）”**；
     - 去掉高中心度节点（拇指 / 掌枢纽）的边会导致最大条件互信息残差，而保留星型中心边能以 $O(|\mathcal{V}|)$ 边数捕获主要跨指相关性（**H1**）。
2. **Proposition 2（局部故障扰动传播上界 — 对应 H3）**：
   - 假设节点 $k$ 遭遇零样本传感器噪声 $\delta o_k$ 或执行器故障 $\delta a_k$。对比两类网络的策略输出灵敏度（Lipschitz 常数传播）：
     - **单体全连接网络 `Monolithic-MLP`**：$\delta o_k$ 通过首层全局权重矩阵直接耦合到全部 20 维动作输出，故障影响半径覆盖全部 6 个节点；
     - **稀疏图分散网络（$K$-hop 消息传递）**：$\delta o_k$ 的直接策略扰动严格被图距离 $\mathrm{dist}_G(i, k) \le K$ 截断（在 `No-Comm` 下为 0 跳传播；在稀疏图下其他非邻接健康手指仅通过平滑物理接触间接感知并自适应补偿），从而给出更紧的故障后回报退化上界。

---

## 4. 实验设计与对比矩阵

### 4.1 官方 MuJoCo Shadow Hand 任务选择（先验通可学性，拒绝噪声结论）
- **主任务**：`HandManipulateBlockRotateZ`（带 92 路触觉传感器变体，在 B0 中由脚本核实安装版本中的精确 Env ID 与 Dense/Sparse 奖励选项）。
- **第二几何验证任务**：`HandManipulateEggRotate`（带触觉传感器变体，验证曲面滚动接触与平面方块接触下拓扑规律的一致性/差异）。
- **与已有工作的清晰界限**：我们在报告 Related Work 中明确区分 **MaMuJoCo**（de Witt et al. 2020）、**Bi-DexHands**（Chen et al. 2022）与 **SMP**（Huang et al. 2020）——本项目的核心切入点在于 **92 路原生触觉下的 6 节点解剖学拆分 + 通信带宽帕累托分析 + 物理接触隐式通道定量剥离 + 零样本单指容错对比**。

### 4.2 6 个核心对比模型（全部官方 25 Hz，零捷径）
1. **`Monolithic-MLP`**（集中式上界 1）：全局全连接 MLP（输入全手状态+92 触觉+物体+目标，输出 20 维动作）。
2. **`Full-Graph-GNN`**（集中式上界 2 / 架构对照）：6 异构节点 + 完全图 $K_6$（**15 条无向边**），把“图架构归纳偏置”和“通信受限”彻底剥离开。
3. **`Palm-Hub-Star`**（稀疏拓扑，**5 条边**）：以掌腕枢纽（Agent 5）为星型中心连接 5 根手指。
4. **`Thumb-Star`**（稀疏拓扑，**5 条边**）：以拇指（Agent 0）为星型中心连接其余 4 指与掌腕枢纽。
5. **`Adjacent-Chain`**（稀疏拓扑，**5 条边**）：按解剖邻接串联 `Hub — Thumb — FF — MF — RF — LF`（同为 5 条边，用于与星型拓扑控制边数变量！）。
6. **`No-Comm`**（下界，**0 条边**）：6 节点完全独立，零显式通信，纯靠物理接触隐式协同。
*(进阶加分项，在主矩阵跑通后开展：`Learned-Gate` 可学习边门控，按边×维度×频率计费扫连续 Pareto 曲线。)*

### 4.3 核心实验矩阵与 5 大评估指标
- **实验 1（H1 拓扑效率 & Pareto 前沿）**：在 `BlockRotateZ`（Regime S）上对比上述 6 个模型（多 seed），报告：**成功率、样本效率曲线、单节点/总参数量与 FLOPs、单步通信标量数/比特数、墙钟推理延迟**。
- **实验 2（H2 隐式接触通道剥离）**：对比 **Regime S（共享物体与目标）vs. Regime H（仅掌枢纽可见目标）**，以及 **有 92 路触觉 vs. 置零触觉**，量化“显式通信”与“物理接触隐式通道”各自的贡献（并计算经验条件互信息/相关性指标）。
- **实验 3（H3 零样本容错压力测试）**：冻结训练好的各模型权重，在部署时零样本注入两类故障：
  - *Fault A（执行器失灵）*：将某根非拇指执行器输出锁死为 0（逐指测试并取均值）；
  - *Fault B（触觉噪声/断联）*：对单个手指的触觉读数注入高斯噪声或全部置零（断联）；
  - 对比各模型相对健康状态的**成功率保持率（Retention Ratio）**。
- **实验 4（跨物体几何泛化对照）**：在 `EggRotate` 上复现核心拓扑对比，检验 H1/H2/H3 在曲面滚动接触下是否成立。

---

## 5. 仓库目录结构（`project/DexCollab/`）

```text
DexCollab/
├── AGENTS.md                        # Coding Agent / Codex 红线守则（严禁捷径）
├── README.md                        # 项目总览与一键复现指南
├── PLAN.md                          # 本文档：Route B 研究规划、理论与 B0-B5 施工单
├── pyproject.toml                   # uv 依赖清单（含 gymnasium-robotics）
├── uv.lock                          # 锁定依赖版本
├── configs/
│   ├── shadow_hand.yaml             # 24-DoF Shadow Hand 环境、6 智能体映射与故障注入配置
│   └── exp_route_b.yaml             # SAC+HER 超参、拓扑矩阵与多 seed 预算配置
├── src/dexcollab/
│   ├── envs/
│   │   ├── shadow_hand_spec.py      # 从 live MuJoCo XML 自动解析并校验 20 执行器 & 92 触觉映射
│   │   └── shadow_hand_marl.py      # 6 异构智能体封装（Regime S/H、拓扑图、故障注入、渲染）
│   ├── models/
│   │   ├── monolithic.py            # Monolithic-MLP（SAC Actor + Critic）
│   │   ├── graph_policy.py          # 6 节点异构编码器 + 图消息传递（含 Full-Graph-GNN & 稀疏拓扑）
│   │   └── critic.py                # CTDE 集中式 Twin-Q Critic
│   ├── algos/
│   │   ├── replay_buffer.py         # 支持多智能体/GoalEnv 的 HER Replay Buffer
│   │   └── sac_her.py               # 统一 CTDE SAC + HER 训练器（兼容单模型与 6 节点图模型）
│   └── utils/
│       ├── hardware.py              # CUDA & MuJoCo 硬件检测
│       ├── metrics.py               # 成功率、样本效率、带宽(floats/bits)、FLOPs、延迟、容错保持率
│       ├── theory.py                # 经验互信息/接触隐式通道估算与 Lipschitz 灵敏度分析
│       └── plotting.py              # 高清学术图（拓扑对比、Pareto、H2 剥离、H3 容错、渲染帧）
├── scripts/
│   ├── inspect_shadow_hand.py       # B0: 自动探查 Shadow Hand XML、传感器映射与 FPS
│   ├── train_shadow.py              # 统一训练入口（支持 6 种模型 × Regime S/H × 任务 × seed）
│   ├── run_topology_matrix.py       # 批量运行 H1/H2 核心实验矩阵
│   ├── eval_fault_tolerance.py      # 零样本单指执行器失效与触觉噪声评估（H3）
│   ├── plot_route_b.py              # 生成全部最终报告高清图与 MuJoCo 渲染关键帧
│   └── evaluate_all.py              # B5: 一键汇总评估与 results/summary.md (MD + LaTeX)
├── tests/                           # 映射完整性、零信息泄露梯度检验、HER/SAC、故障注入单测
├── docs/
│   ├── proposal.md                  # 12/13 Proposal 提交稿（Route B 新题目）
│   ├── theory_notes.md              # Proposition 1 & 2 完整数学推导
│   ├── report/                      # 最终书面报告
│   └── slides/                      # 10–20 页最终汇报 Slides
└── results/
    ├── figures/                     # 高清 PNG (300 DPI) + PDF
    └── logs/                        # 真实训练、评估与标定日志
```

---

## 6. 五周半冲刺排期（2026-12-02 → 2027-01-10）

| 阶段 | 日期 | 核心目标 | 关键交付物 |
| :--- | :--- | :--- | :--- |
| **本周（Week 1）** | 12/02 – 12/07 | B0 探查 + B1 6 智能体封装 + **B2 单体 SAC+HER 跑通高成功率** | 精确传感器映射表 + `BlockRotateZ` 单体成功率 $\ge 75\%$ |
| **Week 2** | 12/08 – 12/13 | **提交 Proposal**；完成 **B3 核心拓扑矩阵（H1 & H2）** | **【DDL 1：12/13 22:59 提交 Proposal】**；6 拓扑 × Regime S/H 对比出数 |
| **Week 3** | 12/14 – 12/20 | 完成 **B4 容错测试（H3）+ 第二几何（`EggRotate`）+ 理论证明** | 故障容错曲线、`EggRotate` 对照、`theory_notes.md` 定稿、全部高清图 |
| **Week 4** | 12/21 – 12/27 | 补多 seed 置信区间 + 进阶可学习边门控（如时间允许）+ **B5 汇总** | 3-seed 误差棒、`results/summary.md`、一键复现脚本 |
| **Week 5–6** | 12/28 – 01/10 | 撰写入选图表的书面报告 + 制作 **10–20 页 Slides** + 代码清理 | **【DDL 2：01/10 22:59 最终提交】** |

---

## 7. 风险控制

1. **20-DoF Shadow Hand 训练不收敛风险**：
   - *对策*：设立硬门禁 **B2**——在动任何多智能体代码前，必须先把 `Monolithic-MLP` + `SAC + HER` 在 `BlockRotateZ` 上调到 $\ge 75\%$ 成功率（同时对比 Dense vs Sparse+HER，并核实最佳并行环境数与批量大小），避免带着烂算法跑完所有拓扑后全员 10% 成功率。
2. **多 seed 算力耗时风险**：
   - *对策*：先用 1 seed 快速验证全流程无 Bug，确认曲线干净后再补齐 3 seeds 算标准差/置信区间；充分利用 RTX 5060 Ti 16GB 与向量化采样。
3. **隐式信息泄露风险**：
   - *对策*：编写严格的 PyTorch 自动微分单元测试——分别对每个节点 $j$ 的私有输入求节点 $i$ 输出动作的雅可比梯度，断言在图 $G$ 不可达时梯度**严格全零**。

---

## 8. Coding Agent / Codex 串行执行施工单（B0 → B5）

> **执行说明（给 Codex / Coding Agent）**：
> 请先完整阅读根目录 [AGENTS.md](AGENTS.md) 与本文档第 1–7 节，严格按 **B0 → B1 → B2 → B3 → B4 → B5** 串行推进。**绝对禁止任何捷径（不降频、不加假延迟、不造假手、不伪造数据）**。每个 Milestone 完成后必须通过验收门禁、勾选进度、汇报真实量化指标，并做一次干净的 `git commit`。

### Milestone B0：安装 `gymnasium-robotics` 并实机探查 Shadow Hand 物理规格
- [x] 运行 `uv sync --extra dev` 安装包含 `gymnasium-robotics` 的最新依赖并更新 `uv.lock`。
- [x] 编写并运行 `scripts/inspect_shadow_hand.py`：
  1. 枚举已安装版本中所有 Shadow Hand 相关注册 Env ID（重点核实 `HandManipulateBlockRotateZ`、`HandManipulateEggRotate`、`HandManipulateBlockRotateParallel` 及其 `TouchSensors` / `Dense` 变体的精确名称）；
  2. 加载真实 MuJoCo 模型，自动提取并导出 `results/logs/b0_shadow_hand_spec.json`：包含精确控制频率（验证 `dt × n_substeps`）、24 个关节名、20 个执行器名与索引、全部 92 个触觉传感器名及其所属连杆/部位、观测字典每个字段的精确维度；
  3. 测速：记录单环境与 `SyncVectorEnv` / `AsyncVectorEnv`（8/16 并行）在当前主机上的真实仿真 FPS，以及离屏 EGL 渲染一帧 RGB 图保存至 `results/figures/b0_shadow_hand_preview.png`。
- [x] 更新 `tests/test_sanity.py` 加入 `gymnasium-robotics` Shadow Hand 加载与渲染冒烟测试。
- **验收门禁**：`uv run pytest -v` 全绿；汇报精确可用 Env ID、20 执行器与 92 触觉传感器的真实映射统计、以及实测仿真 FPS；提交 `git commit`。

实测记录（seed 42）：官方连续触觉主任务为 `HandManipulateBlockRotateZ_ContinuousTouchSensors-v1`。物理步长 0.002 s × 20，单步 0.04 s。92 路观测触觉按 Thumb/FF/MF/RF/LF/Hub 分为 15/17/17/17/18/8；另有 5 个旧指尖传感器未进入官方观测。单环境 1113.8 FPS，Sync 8/16 为 1182.3/1212.3，Async 8/16 为 3583.2/6300.3（控制转移/秒）。完整映射和计时见 [B0 实测日志](results/logs/b0_shadow_hand_spec.json)。测试 12 项通过。

### Milestone B1：构建 6 智能体解剖学封装、图拓扑与零泄露防线
- [x] 基于 B0 实测 JSON，实现 `src/dexcollab/envs/shadow_hand_spec.py` 与 `src/dexcollab/envs/shadow_hand_marl.py`，并补齐 `configs/shadow_hand.yaml`：
  - **严格 6 节点异构划分**：Thumb (5)、FF (3)、MF (3)、RF (3)、LF (4)、Palm-Wrist Hub (2)，验证 20 个执行器、24 个关节、92 个触觉传感器 100% 精确归属且零重叠；
  - **双信息体制**：`obs_regime="shared"`（Regime S：全员可见物体位姿与目标）与 `obs_regime="hub_only"`（Regime H：仅 Palm-Wrist Hub 可见物体位姿与目标，五指仅看局部关节+局部触觉）；支持 `mask_touch=True` 触觉遮蔽消融；
  - **5 种标准无向图邻接矩阵**：`no_comm` (0 边)、`adjacent_chain` (5 边)、`thumb_star` (5 边)、`palm_star` (5 边)、`full_graph` (15 边)，并提供带宽核算函数（每步显式传输标量数 = $2 |E| \cdot d_{\text{msg}}$）；
  - **零样本部署故障注入接口**：`fault_mode` 支持 `"none"`、`"lock_finger:<name>"`（锁定指定手指执行器输出为 0）、`"touch_noise:<name>:<sigma>"` 与 `"touch_dropout:<name>"`（仅用于评估，训练期默认 `"none"`）。
- [x] 编写 `tests/test_shadow_hand_marl.py`：
  - 验证执行器与 92 触觉传感器覆盖率 100%、无重复无遗漏；
  - 验证 Regime H 下扰动物体位姿/目标，五指局部观测严格不变；
  - 验证故障注入生效且不导致 MuJoCo 数值爆炸；
  - 验证所有方法保持官方 25 Hz 物理步长不变。
- **验收门禁**：`uv run pytest -v` 与 `uv run ruff check src scripts tests` 全绿；提交 `git commit`。

实测：24/24 关节、20/20 执行器、92/92 触觉逐项无重叠；6 种几何/奖励组合验证通过。5 图 × 2 体制 × 3 跳数下逐动作探针验证不可达导数严格为零。S 节点观测为 39/39/39/39/42/26 维，H 为 25/25/25/25/28/26 维。锁指测试与官方环境对应零指令轨迹逐步一致。74 项测试及 Ruff 通过。

### Milestone B2（核心可学性门禁）：验证 `Monolithic-MLP` + `SAC + HER` 在官方 Shadow Hand 上高成功率收敛
- [x] 实现统一、高质量、GPU 加速的 **CTDE SAC + HER** 训练框架：
  - `src/dexcollab/algos/replay_buffer.py`：支持 GoalEnv 的 Hindsight Experience Replay（`future` 目标重标策略，支持准确重算 env reward）；
  - `src/dexcollab/models/monolithic.py`：`MonolithicActor` 与 `TwinQCritic`（带观测归一化 running mean/std）；
  - `src/dexcollab/algos/sac_her.py`：自动温度调节 $\alpha$、Twin-Q、Polyak 软更新、周期性确定性评估（每轮评估 $\ge 50$ episodes）、日志落盘与 checkpoint 保存；
  - `scripts/train_shadow.py`：清晰 CLI 支持 `--model monolithic`、任务选择、seed、步数预算与设备配置。
- [x] 在 `BlockRotateZ`（带 92 路触觉，官方 25 Hz，零捷径）上训练 `Monolithic-MLP`：
  - 优先测试最适合该环境的配置（如 Sparse + HER vs Dense + HER，如实记录测试结果与训练墙钟耗时），调优至稳定收敛。
- **验收门禁（硬门禁，未达标不得进 B3）**：
  - `Monolithic-MLP` 在官方 `BlockRotateZ` 上确定性评估成功率 **$\ge 75\%$**（越接近 90%+ 越好），且训练过程无 NaN、单次训练时长可控（能在 RTX 5060 Ti 上支持后续跑完整拓扑矩阵）；
  - `tests/test_sac_her.py` 与全套 `uv run pytest -v` 通过；汇报学习曲线关键节点、最终成功率与总墙钟耗时；提交 `git commit`。

**B2 实测（RTX 5060 Ti，官方 25 Hz，每回合 100 个控制步）**

| 训练运行 | 训练环境步 | 梯度批次 | 末次留出集 | 冻结 checkpoint 新种子复评 | 训练程序墙钟，含内部评估 |
|---|---:|---:|---:|---:|---:|
| Dense，seed 42 | 51,200 | 5,200 | 8/100 | — | 33.99 s |
| Sparse，seed 42 | 588,800 | 72,400 | 75/100 | 73/100 | 344.91 s |
| Sparse，seed 43 | 716,800 | 88,400 | 84/100 | **260/300（86.67%）** | **405.36 s** |

成功由每个回合第 100 步的官方 `info["is_success"]` 判定。seed 42 的两种奖励在 51,200 步时固定验证均为 5/50，另 100 回合各为 Dense 8/100、Sparse 13/100。Sparse 从该点恢复回放、模型和优化器续训。其 588,800 步权重的两批独立评估合计 148/200。seed 43 从头训练，提前停止条件调整为固定的 50 回合验证连续两轮至少 86%，再以新种子的 100 回合检查 75% 门禁。691,200 步的留出结果为 72/100，继续训练后得到表中最终结果。每次留出使用不同回合。

seed 43 固定验证曲线（成功数/50）：0 步 0，51,200 步 16，204,800 步 24，281,600 步 36，307,200 步 27，384,000 步 38，512,000 步 40，665,600 步 45，691,200 和 716,800 步均为 44。重新加载最终权重并冻结归一化后，种子 300001000–300001299 的复评耗时 13.17 s，官方成功率的 Wilson 95% 区间为 82.35%–90.05%。9 个回合末步发生方块与地面接触，其中 3 个满足官方旋转成功条件。权重 SHA-256 及逐回合结果见[独立复评](results/logs/b2_checkpoint_eval_s43.json)。

三次训练共 1,356,800 个训练环境步、166,000 个梯度批次，训练程序累计 784.26 s。内部确定性评估另用 330,000 步，两次独立重载复评另用 40,000 步；设备测速另采 400 步。使用 16 个异步环境、256 样本/批、每 8 个训练环境步一批更新、future HER 的 k=4 和自动温度。单一 Actor 接收 153 维官方观测、7 维目标及两者可计算的 4 维相对四元数，共 164 维。训练期 Actor 有 184,104 个参数，确定性前向的稠密层为 356,352 FLOPs（每个乘加计 2），显式节点间通信为 0。完整日志见 [Dense 42](results/logs/b2_dense_s42.jsonl)、[Sparse 42](results/logs/b2_sparse_s42.jsonl)、[Sparse 43](results/logs/b2_sparse_s43.jsonl) 和[设备测试](results/logs/b2_device_profile.json)。

本机最终权重保存在 `results/checkpoints/b2_sparse_s43.pt`，按仓库规则留在本地。复现训练与复评可使用新的运行名：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/train_shadow.py --model monolithic --reward sparse --seed 43 --steps 1200000 --validation-target 0.86 --run-name b2_reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/verify_shadow_checkpoint.py results/checkpoints/b2_reproduction.pt --episodes 300 --first-seed 300001000 --output results/logs/b2_reproduction_eval.json
```

B2 验收通过 89 项测试及 Ruff 检查。B2 门禁已验收，B3 于确认后启动。

### Milestone B3：实现 6 节点异构图策略并跑通核心拓扑矩阵（验证 H1 & H2）
- [x] 实现 `src/dexcollab/models/graph_policy.py` 与 `src/dexcollab/models/critic.py`：
  - 6 个异构局部编码器（输入维度对应各自真实局部关节+触觉维度）→ 沿图 $G$ 边的消息生成与均值/注意力聚合（固定维度 `msg_dim`，例如 16 或 32）→ 6 个异构局部高斯策略头（输出各自 5/3/3/3/4/2 维动作）；
  - 同一代码路径覆盖 `no_comm`、`adjacent_chain`、`thumb_star`、`palm_star`、`full_graph`（即 **`Full-Graph-GNN` 架构上界**）；
  - CTDE 集中式 Twin-Q Critic 在训练期接收全局状态+20 维联合动作，部署期完全移除；
  - 内置 `profile_compute()` 精确统计：单节点最大参数量/FLOPs、全网总参数量/FLOPs、同设备 1000 次前向平均延迟 (ms)、每步通信标量数与比特数（FP32 = 32 bits/float）。
- [x] 编写 **PyTorch 自动微分零泄露单元测试**（`tests/test_graph_leakage.py`）：
  - 对 5 种拓扑逐一构造带 `requires_grad=True` 的输入，检验图 $G$ 中不可达的节点对 $(j, i)$ 满足 $\|\partial a_i / \partial o_j\| = 0$；确认 `no_comm` 下跨节点梯度全零，Regime H 下五指对物体/目标的直接梯度在 0 跳时为零、仅经 Hub 边传播。
- [x] 实现 `scripts/run_topology_matrix.py` 并运行核心矩阵（`BlockRotateZ`，统一预算、官方 25 Hz、先跑 3 seeds 或先 1 seed 验证后补齐至 3 seeds，严格记录在 `configs/exp_route_b.yaml`）：
  - **实验 1（Regime S，共享物体与目标）**：全部 6 个模型（`Monolithic-MLP`、`Full-Graph-GNN`、`Palm-Hub-Star`、`Thumb-Star`、`Adjacent-Chain`、`No-Comm`）；
  - **实验 2（Regime H，仅掌枢纽可见物体与目标）**：`Full-Graph-GNN`、`Palm-Hub-Star`、`Thumb-Star`、`Adjacent-Chain`、`No-Comm`（加一组 Regime S 下 `mask_touch=True` 触觉遮蔽对照，直接剥离物理接触隐式通道！）。
- **验收门禁**：`uv run pytest -v` 全绿；输出 Regime S 与 Regime H 的完整定量对比表（成功率、样本效率 AUC、带宽、参数/FLOPs/延迟），如实对照检验 **H1 与 H2**；提交 `git commit`。

**B3 实测（BlockRotateZ，RTX 5060 Ti）**

51 次从头训练覆盖 17 个条件，每个条件使用种子 42、43、44。每次 1,000,000 个官方 25 Hz 训练步，123,800 批 SAC+HER 更新；在 41 个验证点分别运行 50 回合，末次冻结策略另测 100 个留出回合。51 次完成运行合计 51,000,000 个训练步、6,313,800 个更新批次及 10,965,000 个评估步。训练程序累计 5.95 小时（含内部评估，有并行运行，累计量不等于主机经过时间）。工作站重启还中断了一次 Monolithic seed 42，最后一条持久化记录为 307,200 训练步、37,200 批更新、65,000 评估步、244.02 秒；该次额外消耗独立记录，完整预算的重跑计入矩阵。

- **H1**：Regime S 下，Full-Graph、Palm-Hub-Star、Thumb-Star、Adjacent-Chain 的末次成功率依次为 80.0% ± 1.0 pp、73.0% ± 8.2 pp、75.0% ± 3.6 pp、62.7% ± 9.3 pp（均值 ± 种子样本标准差）。两个星型的每步消息均为 160 个 FP32 标量，占全图 480 个标量的三分之一。Palm-Star / Thumb-Star 相对全图的配对均值差为 -7.0 / -5.0 个百分点，相对链为 +10.3 / +12.3 个百分点。两个星型在三个配对种子上均超过链式策略。预先未设等效界值，三个种子只作描述性比较。
- **H2**：Full-Graph 相对 No-Comm 的成功率配对均值差在 S（原生触觉）、H（原生触觉）、S（屏蔽触觉）分别为 +20.3、+58.3、+13.0 个百分点；两个消融相对 S 的差中差为 +38.0、-7.3 个百分点。两种消融中只有一种扩大了该差距，H2 仅获部分支持。触觉消融测量传感输入的贡献，物理接触动力学在全部条件中保持一致。

[完整比较表](results/b3_matrix.md) 给出成功率、验证 AUC、逐步带宽、最大节点/总参数与稠密 FLOPs、同设备推理延迟及配对对照。[机器可读统计](results/logs/b3_metrics.json) 保留各种子的学习曲线、逐回合留出结果、各节点预算和 batch=1 测速；[清单](results/logs/b3_matrix.json) 记录训练日志、权重与样本轨迹路径及 SHA-256。通过 144 项测试及 Ruff 检查。

### Milestone B4：零样本容错压力测试（H3）、第二几何对照、理论证明与高清出图
- [x] 实现 `scripts/eval_fault_tolerance.py`（检验 **H3**，零重训、零捷径）：
  - 加载 B3 训练好的 6 类模型权重，分别执行：
    1. **单指执行器失效**（依次锁死 FF / MF / RF / LF 执行器输出为 0，每场景 $\ge 100$ episodes）；
    2. **单指触觉噪声与断联**（注入 $\sigma \in \{0.5, 1.0, 2.0\}$ 噪声及置零断联）；
  - 计算各模型相对健康状态的成功率与**性能保持率（Retention Ratio）**，结果存至 `results/logs/b4_fault_tolerance.json`。
- [x] **第二几何验证（`EggRotate`）**：在曲面滚动任务 `EggRotate`（带触觉传感器）上跑完核心 6 模型对比（Regime S），验证结论是否跨物体几何成立。
- [x] **完善理论证明与定量标定**：
  - 补全 `docs/theory_notes.md` 中 Proposition 1（通信图缺失边条件互信息界与隐式接触通道）与 Proposition 2（稀疏图故障传播 Lipschitz 上界）的严谨推导；
  - 实现 `src/dexcollab/utils/theory.py`，用 B3 真实回放轨迹估算隐式接触信息量（如局部触觉对邻居动作/物体运动的预测力或经验互信息）与故障灵敏度实测值（雅可比范数 $\|\partial a_{-k} / \partial o_k\|$）。
- [ ] *(可选扩展，本轮未执行)*：在 `BlockRotateZ` 上增加 `Learned-Gate` 稀疏边门控，按通信预算扫出连续 Pareto 点。
- [x] 实现 `scripts/plot_route_b.py` 与 `src/dexcollab/utils/plotting.py`，导出全套高清图（300 DPI PNG + PDF）至 `results/figures/`：
  1. `fig1_hand_topology_and_rollout.{png,pdf}`：Shadow Hand 6 节点解剖拓扑示意图 + MuJoCo 真实操作连续关键帧；
  2. `fig2_topology_pareto.{png,pdf}`：成功率 vs. 通信带宽（floats/step）Pareto 曲线 + 样本效率学习曲线（展示 H1）；
  3. `fig3_implicit_contact_channel.{png,pdf}`：Regime S vs Regime H vs 无触觉对照柱状图与触觉预测力分析（展示 H2）；
  4. `fig4_fault_tolerance.{png,pdf}`：执行器失灵与触觉噪声下的性能保持率对比曲线 + 实测梯度故障传播矩阵热力图（展示 H3）；
  5. `fig5_cross_geometry_egg.{png,pdf}`：`BlockRotateZ` vs `EggRotate` 跨物体几何对比图。
- **验收门禁**：所有图由真实日志生成并逐一检查无排版遮挡；`uv run pytest -v` 全绿；提交 `git commit`。

**B4 实测**（2026-12-03）。[零样本日志](results/logs/b4_fault_tolerance.json)覆盖 18 个冻结权重 × 25 种条件 × 100 个配对回合，共 450 万控制步。在 σ=2 时，单体、拇指星型和无通信的绝对成功率分别为 68.0%、73.1%、61.1%，按训练种子求保持率后平均为 75.3%、90.4%、97.6%。四指依次锁零时，单体绝对成功率最高（72.8%），触觉断联亦为单体最高（91.3%）。H3 仅在部分故障与指标上获支持。

[EggRotate 对照](results/b4_egg_matrix.md)采用同预算、原生触觉独立训练，共 1,800 万训练步；单体、全图、掌腕星、拇指星、链、无通信分别为 93.0%、88.7%、81.7%、76.7%、67.0%、47.0%。两个星型的三种子平均值仍超过链式；掌腕星和拇指星的均值排序随几何而变。

[理论笔记](docs/theory_notes.md)给出两个带假设的证明；[校准日志](results/logs/b4_theory.json)覆盖 81,600 条转移与 4,080 个真实状态的雅可比。五幅 PNG（300 DPI）和 PDF 已逐图检查；图 1 的[原始帧日志](results/logs/b4_rollout.json)记录同一回合的帧哈希。B4 全套 pytest 148 项通过，Ruff 通过。可选 Learned-Gate 未纳入六架构矩阵。

### Milestone B5：一键汇总复现、代码质检与进度收尾
- [x] 实现 `scripts/evaluate_all.py`：统一复评所有保存的最终模型，生成 `results/summary.md`（包含可直接贴进报告的 Markdown 表格与 LaTeX 表格）。
- [x] 更新 `README.md`（补齐完整复现命令与核心结果摘要）与 `PLAN.md`（更新所有勾选框并记录实测关键结论）。
- [x] 执行全套质检：`uv run ruff check src scripts tests` 与 `uv run pytest -v`。
- [x] 核查 `git status`（大体积 `.pt` 权重与临时文件不被误追踪），完成最终干净 `git commit`。

**B5 实测**（2026-12-03）。[统一复评记录](results/logs/b5_reevaluation.json)覆盖全部 72 个完成训练的检查点（B2 3 个、B3 51 个、B4 18 个）。每个冻结策略使用同一组新种子 420000000–420000099，在 CPU 上以 25 Hz 确定性运行 100 回合，合计 7,200 回合、720,000 个控制步。71 个权重与此前归档的 SHA-256 一致；B2 dense 先导实验首次在 B5 记录哈希，并核对了原始配置、步数与更新数。

[完整报告](results/summary.md)提供逐训练种子结果、均值和样本标准差、预算及八张可复制 LaTeX 表；[README](README.md)列出从训练到冻结复评的复现命令。在 BlockRotateZ 的 S 原生触觉条件，单体、全图、掌腕星、拇指星、链、无通信的成功率分别为 84.0%、77.7%、69.0%、71.7%、61.0%、60.7%；EggRotate 上分别为 94.3%、90.7%、82.0%、78.0%、68.3%、44.7%。目标限于掌腕可见使全图相对无通信的差距扩大 35.7 个百分点（原留出集 +38.0）；屏蔽触觉的对应变化为 +1.3 个百分点（原留出集 −7.3），方向未复现。

B5 验收：默认汇总命令重验 72/72 个检查点；全套 pytest 149 项通过，Ruff 通过。Git 跟踪复评日志及汇总报告，模型权重由本地训练生成。

## 9. Theory-guided closed loop（2026-12-07，基于 Phase 1 `28b15f5`）

T1/T2 原授权要求严格串行并在 T2 后停止；两阶段已验收，用户于 2026-12-07 明确授权以下 T3。
不修改 `configs/exp_route_b.yaml`、`results/summary.md`、任何 `b0_`–`b5_` 日志或用户 proposal/visualize 文件。
保持原版 mean-aggregation GraphActor、官方 25 Hz、健康训练和全部 72 个旧 checkpoint 兼容。

### Stage T1：理论与冻结 Phase 1 校准
- [x] 修复线性触觉探针：训练折标准化、±5 SD 裁剪、重新居中，保留原始最大 z-score。
- [x] 实现雅可比耦合、缺失边 L2/L1 割能量、确定性最大生成树并覆盖单元测试。
- [x] 两任务各 3 个集中式教师在固定配对健康状态库上校准，记录 B5 Spearman 与 5 边拓扑。
- [x] 完善 Corollary 1.1、Remark 2.1 和三项实践机制，明确局部近似与成功率推论的适用条件。
- [x] 全套 pytest / Ruff 通过，记录量化结果并提交 T1。

T1 实测：固定健康状态库每任务 48 回合、240 个采样状态 × 3 教师，RMS 割能量与 B5 成功率的 Spearman ρ 为 Block −0.9 / Egg −1.0；两任务最大生成树均为掌腕星（5 边、160 scalars/step），割能量分别 7.047716 / 7.518049。历史“各自轨迹平均范数后平方”口径双任务 ρ=−1，但 Block 两星差仅 0.001123，不能声称稳健完美排序。全部 51 个触觉探针重算，原 −838.216 异常修复为 +0.035613，保留原始 z=15743.670415。72/72 旧权重健康动作与数值探针指纹逐字节一致。

验收：166 项 pytest 通过，Ruff 通过；175 个受保护文件哈希未变。主机 NVIDIA 内核 580.178.04 与系统库 580.196.07 不一致，使用 `/tmp/dexcollab-nvidia-580.178.04/lib` 的官方校验库作进程级 CUDA/EGL 修复，无系统安装。T1 零新增环境交互，复用 6M 教师训练步。用户已确认 T2 教师改用完成的 seed-42 `..._s42_retry1.pt`（1M 步），不用中断的 307,200 步文件。

### Stage T2：BlockRotateZ seed 42 四组消融
- [x] 新增任务专属 5 边图、逐节点精确消息谱约束和同种子冻结教师退火 Gaussian KL。
- [x] 不可达节点严格零梯度、谱范数与重载、教师冻结、退火归零、72 旧权重动作指纹测试。
- [x] 顺序完成 4 × 1M 学生步：MST、Thumb+KL、MST+KL、MST+KL+SN。
- [x] 按 B4/B5 原配对种子评估健康、Lock、Noise σ=0.5/1/2/4、Dropout；披露保持率、雅可比和计算/样本账本。
- [x] 写入 `results/logs/t2_seed42_gate.json` 和 `results/summary_t2.md`；pytest / Ruff 通过并提交 T2。
- [x] 完整报告已生成；提交后停在 T2，等待用户审查与 T3 决策。

T2 实测：四组各完成 1,000,000 步、123,800 批更新，依次训练并立即冻结评估。B5 健康成功率为 MST 70%、Thumb+KL 76%、MST+KL 81%、MST+KL+SN 80%；B4 同组健康为 75%/87%/95%/90%。σ=4 绝对成功率为 56.2%/76.6%/82.8%/75.2%，保持率为 74.93%/88.05%/87.16%/83.56%。平均跨节点雅可比范数为 0.533522/0.671568/0.523294/0.481099。MST 是已有掌腕星；选图单独未获收益，蒸馏改善此 seed 的结果，而 SN 虽降低雅可比却未改善成功率。不得将单 seed 描述写成多 seed 定论。

完整对比见 [T2 报告](results/summary_t2.md) 与 [T2 gate](results/logs/t2_seed42_gate.json)。所有学生均为 160 FP32 scalars/step，每节点分配 14,042 参数 / 27,008 确定性稠密 FLOPs；总 Actor 参数 84,252。SN 六节点最大实测谱范数为 0.99999818。三组蒸馏的全部 21 个后半程记录点 KL、β、加权 KL 均严格为零。

验收：202 项 pytest 与 Ruff 通过；[完整性核验](results/logs/t2_validation.json)确认 72/72 旧动作指纹、175/175 受保护文件哈希、官方 25 Hz、教师及学生权重身份、样本账本和不可达雅可比。新增 6.30M 交互 = 4M 学生训练 + 0.86M 内部评估 + 1.44M 冻结评估；另复用 1.04M 归档评估。蒸馏教师的 1M 历史步在三组间复用，且属于 T1 3M Block（双任务合计 6M）图设计教师预算，不重复计为新交互。CPU/GPU 吞吐与同设备延迟均已实测。T3 未启动。

### Stage T3：3-seed 跨几何闭环与公平蒸馏对照（已获用户授权）
- [x] 冻结保护清单，核验同种子完整教师、72 个旧权重及 T2 复用证据。
- [x] Block：Palm/MST+KL、Thumb+KL、Full-Graph+KL 各 seeds 42/43/44；复用 T2 两个 seed42，新增 7 次 1M 训练。
- [x] Egg：Palm/MST+KL、Thumb+KL 各 seeds 42/43/44；新增 6 次 1M 训练。
- [x] 全部 51 个策略按统一 B5 种子复评/核验归档；21 个 Block 策略完成 B4 30 条件与 3-seed 雅可比分析。
- [x] 汇总 3-seed 均值、样本 SD、配对差、计算/带宽与复用教师账本；生成 `t3_matrix.json`、`t3_fault_tolerance.json`、`summary_final.md`。
- [x] 生成并目视检查 fig6/fig7 的 300 DPI PNG 与单页 PDF，保留 fig1–fig5。
- [x] 补充理论笔记、README，运行全套 pytest/Ruff、72 指纹和全部保护哈希核验，提交 T3。

T3 固定协议：官方 25 Hz，Regime S、原生触觉、Sparse SAC+HER、每学生 1M 步、123800 批更新，KL 系数 0.1 在前 500k 线性退火至零。所有教师同任务同种子；不扩展 Spectral Norm。T2 的谱约束结果只作为单种子机制消融，不能据此证明结构隔离已经充分。新数据使用 t3_ 前缀；按用户明确指定命名的 fig6/fig7 与 summary_final.md 为例外。图文只陈述实测支持的结论。

T3 实测：13 次新训练全部完成，另原样复用 T2 两个 seed42，形成 15 个学生。Block B5 的 MST+KL / Thumb+KL / Full-Graph+KL 分别为 82.33±2.31% / 77.00±4.58% / 82.00±4.00%；MST 相对 Thumb 的配对差 +5.33±2.52 pp，三种子均正。相对同蒸馏 Full-Graph，MST 的 B5 配对差 +0.33±2.31 pp，σ=4 +2.80±3.67 pp，但 B4 健康 −3.00±3.61 pp、Lock −1.00±0.43 pp，故结论是 160/480 带宽下的实测权衡，不能宣称全面支配。

Block MST+KL 的 σ=2/4 绝对成功率 85.40±1.80% / 82.33±0.99%，相对原单体配对提升 +17.40±1.74 / +21.80±1.31 pp；两项在三个种子均正。MST / Full+KL / 单体的平均跨节点私有雅可比为 0.548042±0.027694 / 0.893708±0.095325 / 1.317536±0.054521。

Egg B5 的 MST+KL 为 93.67±4.16%（95/97/89），Thumb+KL 为 95.00±1.73%（94/97/94）；相对各自原星型均改善，但 MST−Thumb 为 −1.33±3.21 pp（+1/0/−5）。预期的跨几何稳定 MST 优势未获支持；保留 T1 固定掌腕星，不按测试结果重选图。原单体为 94.33±0.58%。

新增 T3 交互 18.425M = 13M 学生训练 + 2.795M 内部评估 + 2.630M 冻结评估；另复用 T2 学生训练 2M、内部评估 0.430M、归档冻结评估 4.180M。新训练累计 1,609,400 批更新，程序耗时合计 1.716 小时（含内部评估，最多两任务并行，不能视为主机经过时间）。36 个历史基线与 15 个学生共 51M 已完成 Actor 训练步；6M 教师历史已包含于 36M 基线，且同时用于 T1 选图，不重复计费。全部 51 个模型在训练结束后完成同设备 CPU/GPU 延迟测量。

T3 验收：223 项 pytest 通过，Ruff 通过。[独立核验](results/logs/t3_validation.json)确认 72/72 旧权重动作指纹、383/383 受保护文件哈希、15 个学生的教师/预算/退火身份、51 个 B5 Actor、21×30 个 B4 条件、21 份重算的 240 状态雅可比及 422 项配对统计。fig6/fig7 的 300 DPI PNG 与单页 PDF 已逐张目视检查；临时预览已清理，模型与轨迹文件未追踪。[最终 Markdown/LaTeX 报告](results/summary_final.md)完整保留跨几何选图未稳定占优的结果。首次独立审计发现 FLOPs 说明字段的旧/新措辞不同，修复新校验器后完整审计通过，实验数据未改动。
