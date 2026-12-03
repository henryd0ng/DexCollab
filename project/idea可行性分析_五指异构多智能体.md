# 可行性分析：把五指灵巧手当作“异构小模型网络”

> 对应课程：SI252 强化学习，课程项目 *Networked Model Collaboration*
> 时间点：开题（题目＋组员）**2026-12-13 22:59** 截止；最终提交（代码＋报告＋10–20 页 slides）**2027-01-10 22:59** 截止

---

## 1. 结论（先说结果）

**可行，而且和题目贴得很紧**，前提是做三处调整：

| 维度 | 评价 | 说明 |
|---|---|---|
| 和题目的契合度 | ★★★★★ | 题目要研究“**异构小模型＋算力预算＋通信代价**的网络，**在什么条件下**能在**多个指标**上超过一个大模型”。5 个手指 agent ＝ 异构小模型；手指之间传消息 ＝ 通信代价；整手集中式策略 ＝ “单个大模型”（诸葛亮）。题目列出的 Robotic RL、Multi-agent RL、Deep RL、CMDP、POMDP 这里都能用上 |
| 自由度划分有没有依据 | ★★★★★ | 你的划分 **5+3+3+3+6 = 20**，正好是 Shadow Hand 的 20 个驱动器（仿真里标准动作维度就是 20）：拇指 5、食指 3、中指 3、无名指 3、小指 4 ＋ 手腕 2 |
| 新颖性 | ★★★☆☆ | “一根手指一个 agent”已经有人做过（例如 FMSR+IS，arXiv:2309.07349；Bi-DexHands；MaMuJoCo 的按关节拆分）。**所以贡献点不能只是“手指 MARL 能跑通”**，要放在“**在什么条件下**网络能赢过大模型”的理论刻画和实验相图上 |
| 算力可行性（只用你的笔记本） | ★★★★☆ | RTX 3060 Laptop 6GB，Ryzen 7 5800H（8 核 16 线程），16GB 内存。**MuJoCo（CPU）这条路完全够用**；Isaac Lab 低于官方推荐配置，不建议在本机跑 |
| 风险 | 中等 | 灵巧手在手内操作上很难训练 → 用“任务阶梯”和一个能解析分析的玩具模型来对冲（见 §4） |

### 需要调整的三点

1. **手腕不要随手并到小指里**。手腕 2 个自由度带动整只手的坐标系，是影响所有手指的“全局执行器”，在解剖和力学上都和小指无关。建议：
   - 主方案：**6 个 agent**（拇指 5 / 食指 3 / 中指 3 / 无名指 3 / 小指 4 / 手腕 2）；或者让手腕当一个“协调者”（分层结构）；
   - 你原来的 5-agent 划分（小指＋手腕＝6）留作**消融实验**：“怎么分组”本身就是一个研究变量（分区对协调损失的影响）。
2. **异构性要讲准确**。食指、中指、无名指结构上**完全一样**（都是 3 DoF），真正的异构在于**拇指（对掌，和每根手指都要配合）和其余手指**，以及不同手指在任务里的**角色**不同。可以加一组消融：食指、中指、无名指**共享参数**还是各自独立。这一点反而能变成卖点：“结构异构 vs 角色异构”。
3. **研究问题要落在“条件”上**，不能只停在“分布式比集中式好”。建议的核心问题是：

   > 在手指之间耦合强度 κ、通信预算 C、单个 agent 算力预算 B 三者给定时，什么区域里 5 个小模型组成的网络在 {样本效率、推理算力/延迟、鲁棒性、适应性} 上能超过一个集中式大策略？

---

## 2. 建模（题目要求的“数学建模＋理论分析”部分）

### 2.1 形式化：带通信代价的网络化 Dec-POMDP / CMDP

- 智能体 $i \in \{T, I, M, R, L, W\}$，动作 $a_i \in \mathbb{R}^{d_i}$，$d = (5,3,3,3,4,2)$，$\sum_i d_i = 20$
- 局部观测 $o_i$：本手指的关节角和角速度、指尖位置、（可选）触觉；物体位姿和目标作为“视觉广播”，所有 agent 共享
- 通信：沿图 $G=(V,E)$ 的边发消息 $m_{j\to i}\in\mathbb{R}^{k}$，每步通信代价为 $c_t=\sum_{(j,i)\in E} g_{ji,t}\cdot k$，其中 $g_{ji,t}\in\{0,1\}$ 是可学习的门控
- 算力预算：每个 agent 的策略参数量（或 FLOPs）满足 $|\theta_i|\le B_i$
- 优化目标（CMDP）：

$$
\max_{\pi_1,\dots,\pi_N}\ J(\pi)=\mathbb{E}\Big[\sum_t \gamma^t r_t\Big]\quad \text{s.t.}\quad \mathbb{E}\Big[\sum_t \gamma^t c_t\Big]\le \bar C,\ \ |\theta_i|\le B_i
$$

  用拉格朗日对偶求解：$\mathcal L = J - \lambda(C-\bar C)$，对 $\lambda$ 做对偶上升。

**拇指为中心的解剖学通信拓扑**（拇指要和每根手指对掌，相邻手指之间也有耦合）：

```mermaid
graph LR
    T["拇指 5DoF"] --- I["食指 3DoF"]
    T --- M["中指 3DoF"]
    T --- R["无名指 3DoF"]
    T --- L["小指 4DoF"]
    I --- M
    M --- R
    R --- L
    W["手腕 2DoF"] -.广播.- T
    W -.广播.- I
    W -.广播.- M
    W -.广播.- R
    W -.广播.- L
```

对比的拓扑：不通信 / 解剖图（上图）/ 全连接 / 学习出来的门控通信。

### 2.2 理论分析的主线：一个“偏差和方差”式的胜负条件

网络（分布式）和大模型（集中式）的性能差可以拆成三项：

$$
J_{\text{net}} - J_{\text{big}} \approx \underbrace{\Delta_{\text{est}}(N_{\text{samples}}, \{d_i\}, \{B_i\})}_{\text{分解带来的估计/探索收益}\ (+)} \;-\; \underbrace{\Delta_{\text{coord}}(\kappa, k\text{-hop})}_{\text{协调损失}\ (-)} \;-\; \underbrace{\lambda\, C_{\text{comm}}}_{\text{通信代价}\ (-)}
$$

- **协调损失**：可以借用网络化 MARL 里的**指数衰减性质**（Qu, Wierman, Li 2020，*Scalable RL of Localized Policies for Multi-Agent Networked Systems*）：如果耦合满足 $(c,\rho)$-指数衰减，用 $k$ 跳邻居信息的局部策略满足 $J^*-J_k \le O\!\big(c\,\rho^{k+1}/(1-\gamma)^2\big)$。不通信（k=0）时损失和耦合强度 κ 成正比；每多通信一跳，损失按指数下降，但通信代价线性上升 → **存在最优通信半径 k\***。
- **估计收益**：每个 agent 只探索 $d_i$ 维动作，策略更小；如果奖励能**按手指分解**（存在局部 credit），策略梯度方差大约从 $O(d)$ 降到 $O(\max_i d_i)$ 量级。**这个收益依赖于奖励可分解**；只有全局稀疏奖励时，多智能体策略梯度的方差反而可能更大（Kuba et al., NeurIPS 2021）。这正好是一个“条件”。
- **推论（可以作为报告的主命题）**：当耦合 κ 足够弱、或者通信预算足以覆盖强耦合边（拇指到其他手指）时，网络在样本效率和单 agent 算力上占优；当 κ 很强、通信又很贵时，大模型占优。实验上画出 **(κ, C̄) 相图**，标出“网络胜 / 大模型胜”的分界线，这会是 slides 里最有分量的一张图。

### 2.3 可解析的玩具模型（强烈建议做，保证有理论结果可写）

用**线性二次（LQ）耦合到达问题**，或者连续上下文赌博机：5～6 个 agent，动作维度按上面的 $d_i$，奖励为

$$
r = -\sum_i \|x_i - g_i\|^2 \;-\; \kappa\,\Big\|\sum_i W_i x_i - g_c\Big\|^2
$$

κ 精确可调。这时集中式最优解、去中心化最优解、k 跳通信下的解都能（近似）写成闭式，能**直接验证** §2.2 的界，CPU 上几分钟就能跑完。

---

## 3. 实验设计

### 3.1 任务阶梯（耦合强度从低到高）

| 级别 | 任务 | 耦合 κ | 说明 |
|---|---|---|---|
| L0 | LQ 玩具模型 | 连续可调 | 验证理论 |
| L1 | `HandReach(Dense)`：5 个指尖分别到达目标点 | ≈0（奖励天然按手指分解） | 网络应该明显占优 |
| L1.5 | **拇指对掌任务**（自定义）：拇指指尖依次和指定手指指尖捏合 | 中（以拇指为中心） | 突出拇指的特殊角色，和“对掌核心”这个设定呼应 |
| L2 | `HandManipulateBlockRotateZ(Dense)`：方块绕 z 轴旋转 | 中到高 | 典型的手内操作 |
| L3（可选） | `HandManipulateBlock/Egg/Pen` 全姿态重定向 | 高 | 做不出来也没关系，作为“大模型占优区”的证据 |

> 以上环境来自 Gymnasium-Robotics（MuJoCo），动作空间都是 `Box(-1,1,(20,))`，驱动器顺序：`[0:2]` 手腕，`[2:5]` 食指，`[5:8]` 中指，`[8:11]` 无名指，`[11:15]` 小指，`[15:20]` 拇指。按这个索引切开就是你的 agent 划分。

### 3.2 方法对比

| 编号 | 方法 | 角色 |
|---|---|---|
| B1 | 集中式 PPO，大 MLP（如 3×512） | “诸葛亮”大模型 |
| B2 | 集中式 PPO，参数量 ≈ 各小模型之和 | 算力公平的对照 |
| N1 | IPPO：每根手指一个小 MLP（如 2×64），不通信 | 纯分布式 |
| N2 | MAPPO（集中式 critic，执行时分布式），不通信 | CTDE |
| N3 | MAPPO ＋ 解剖图通信 | 结构先验 |
| N4 | MAPPO ＋ 全连接通信 | 通信上界 |
| N5 | MAPPO ＋ 门控通信 ＋ 拉格朗日通信预算（CMDP） | **核心方法** |
| (opt) | HAPPO（异构智能体顺序更新，Kuba et al. ICLR 2022） | 针对异构 agent 的理论保证 |
| 消融 | 5 agent（手腕并入小指）vs 6 agent；食指/中指/无名指共享参数 vs 独立 | 分组方式和异构性 |

### 3.3 评估指标（题目要求“多个指标”）

1. **任务性能**：固定样本预算下的成功率和回报
2. **样本效率**：达到 X% 成功率所需的环境步数
3. **算力和延迟**：总参数量、推理 FLOPs；并行时的延迟取各 agent 中的最大值 $\max_i \text{FLOPs}_i$，对比大模型的 FLOPs（对应题目里神舟笔记本 vs 天河一号的比喻）
4. **鲁棒性**：单指故障（关节锁死、执行器噪声、agent 掉线）、消息丢包，看性能怎么退化
5. **适应性/模块化**：改变一根手指的形态（例如拇指长度 +20% 或关节限位缩小），只微调这一个 agent，和微调整个大模型比较需要多少样本
6. **通信效率**：性能和每步通信比特数的 Pareto 曲线

---

## 4. 需要的资源

### 4.1 硬件（已检测你的机器）

| 项 | 你的配置 | 是否够用 |
|---|---|---|
| CPU | Ryzen 7 5800H，8 核 16 线程 | ✅ MuJoCo 物理仿真主要吃 CPU，可以开 12～14 个并行环境 |
| GPU | RTX 3060 Laptop 6GB | ✅ 小 MLP 训练绰绰有余；❌ Isaac Lab/Isaac Sim 偏紧（官方推荐配置大约是 8GB 以上显存、32GB 内存） |
| 内存 | 16GB | ✅ MuJoCo 路线够用 |
| WSL2 | 已有 Ubuntu（WSL2） | 可选：以后想用 MuJoCo MJX/JAX 做 GPU 并行仿真时用 |
| 额外算力（可选） | 学校集群或 AutoDL 租卡/租 CPU | 多 seed 大规模扫参时用；如果要上 Isaac Lab，租一张 4090 |

**算力估计**：一次 L1/L2 训练大约 10M–20M 步，本机约 0.5–2 小时。7 种方法 × 3 个任务 × 3 个 seed ≈ 60 次，本机大约 60–100 小时，靠晚上挂机能完成，但比较紧 → 建议先砍到核心对比（B1、B2、N2、N5），其余放到集群上跑。

### 4.2 软件

- **Python 环境**：你本机是 Python 3.8.8，太旧，需要新建 **Python 3.10** 的 conda 环境
- 仿真：`mujoco`（≥3.x）、`gymnasium`（≥1.0）、`gymnasium-robotics`；可选 MuJoCo Menagerie 里的 Shadow Hand 模型（做自定义任务时用）
- 学习：`torch`（CUDA 12.x）；建议**自己写 CleanRL 风格的单文件 PPO/MAPPO**（大约 500～800 行），这样异构 actor、通信门控、预算约束都好改。备选：`skrl`（支持 IPPO/MAPPO）、`BenchMARL`/`TorchRL`
- 多智能体接口：`pettingzoo`（ParallelEnv）包装器
- 记录和画图：`tensorboard` 或 `wandb`、`matplotlib`、`seaborn`、`pandas`

### 4.3 必读文献（按优先级）

1. Yu et al., 2022. *The Surprising Effectiveness of PPO in Cooperative MARL*（MAPPO）
2. Kuba et al., ICLR 2022. *Trust Region Policy Optimisation in Multi-Agent RL*（HATRPO/HAPPO，针对异构 agent）
3. Qu, Wierman, Li, 2020. *Scalable RL of Localized Policies for Multi-Agent Networked Systems*（指数衰减性质，理论主线）
4. Tao et al., 2023. *Stable In-hand Manipulation with Finger Specific Multi-agent Shadow Reward*（arXiv:2309.07349，最直接的相关工作，要在报告里说明和它的区别）
5. Chen et al., NeurIPS 2022. *Bi-DexHands*；Peng et al., 2021. *FACMAC*（MaMuJoCo 按关节拆分 agent）
6. OpenAI, 2018. *Learning Dexterous In-Hand Manipulation*（集中式大模型的代表）；Plappert et al., 2018（Gymnasium 灵巧手环境出处）
7. 门控通信：Singh et al. *IC3Net*；Das et al. *TarMAC*
8. Kuba et al., NeurIPS 2021. *Settling the Variance of Multi-Agent Policy Gradients*

---

## 5. 操作步骤和时间线

### 第 0 步：搭环境（半天）

```powershell
conda create -n handmarl python=3.10 -y
conda activate handmarl
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install "mujoco>=3.1" "gymnasium>=1.0" gymnasium-robotics pettingzoo tensorboard matplotlib seaborn pandas
# 验证（环境版本号以你安装的 gymnasium-robotics 为准，可能是 -v2/-v3）
python -c "import gymnasium as gym, gymnasium_robotics as gr; gym.register_envs(gr); e=gym.make('HandReachDense-v2'); print(e.action_space); print([e.unwrapped.model.actuator(i).name for i in range(e.unwrapped.model.nu)])"
```

### 推荐的代码结构

```
project/
├── envs/
│   ├── finger_partition.py   # 按驱动器名把 20 维动作切成 5/6 个 agent；构造各自的局部观测
│   ├── marl_wrapper.py       # Gymnasium → PettingZoo ParallelEnv；加入通信通道、故障注入
│   └── tasks/thumb_oppose.py # 自定义拇指对掌任务（L1.5）
├── toy/lq_coupled.py         # L0 玩具模型和理论验证
├── algos/
│   ├── ppo_central.py        # B1/B2
│   ├── mappo.py              # N1/N2（异构 actor，各自的输入/输出维度）
│   └── comm.py               # 消息编码器、门控、拉格朗日预算
├── experiments/              # 扫参配置、robustness/adaptation 评测脚本
└── report/                   # 图、报告、slides
```

### 时间线（约 5.5 周）

| 时间 | 任务 | 产出 |
|---|---|---|
| 12/03–12/09 | 搭环境；跑通集中式 PPO 在 HandReach 上；写 LQ 玩具模型 | baseline 曲线、玩具模型初步结果 |
| 12/10–12/13 | **提交开题**（题目＋组员）；多智能体包装器、IPPO/MAPPO | 开题提交 |
| 12/14–12/20 | 通信模块＋CMDP 预算；L1.5 拇指对掌任务；L2 RotateZ | 主实验初步结果 |
| 12/21–12/29 | 扫参画 (κ, C̄) 相图；鲁棒性和适应性实验；消融 | 主要图表 |
| 12/30–01/05 | 理论推导定稿（指数衰减界＋胜负条件）；补实验 | 报告初稿 |
| 01/06–01/10 | 报告、10–20 页 slides、整理代码；团队项目写清分工 | 最终提交 |

**组队分工建议（3 人）**：A 负责理论和玩具模型；B 负责环境、任务和集中式 baseline；C 负责 MARL、通信算法和扫参。

**开题题目候选**：
- *Five Fingers vs. One Brain: When Do Heterogeneous Finger Agents Outperform a Monolithic Policy under Compute and Communication Budgets?*
- 《五指胜诸葛：通信与算力受限下异构手指智能体网络何时优于集中式大策略》

---

## 6. 主要风险和应对

| 风险 | 应对 |
|---|---|
| 手内操作（L2/L3）训练不出来 | 用 Dense 奖励；先做 RotateZ；即使 L3 失败，也能当作“强耦合区大模型占优”的证据，结论依然完整 |
| MARL 的非平稳性和 credit assignment 问题 | 用 CTDE（集中式 critic）；可以加每根手指的局部 shaping 奖励（例如指尖接触） |
| 和已有工作撞车 | 强调贡献是“预算约束下的胜负条件＋相图＋理论界”，而不是“手指 MARL” |
| 物体位姿“免费共享”被质疑等于偷偷通信 | 在报告里明确：物体状态来自共享视觉，是公共观测；手指间消息才是要付代价的通道。可以加一组实验：去掉共享物体信息 |
| 本机算力不够 | 减少 seed 和方法数，或者用学校集群/AutoDL；进阶方案是在 WSL2 里用 MJX 做 GPU 并行 |
| 负结果（网络全面输给大模型） | 题目问的是“在什么条件下”，负结果加上清楚的边界刻画同样是合格答案 |
