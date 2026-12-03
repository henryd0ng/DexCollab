# DexCollab：算力与通信受限下的异构具身小模型协同控制

**DexCollab** 是上海科技大学 **SI252 Reinforcement Learning** 课程项目（*Networked Model Collaboration*）的代码与实验仓库。项目围绕一个核心科学问题展开：

> **当单节点算力受限且节点间通信存在带宽代价时，按解剖结构与感官分工拆分的异构小模型网络（“臭皮匠网络”），在什么条件与哪些指标上能够胜过全知全能的集中式单一大模型（“诸葛亮大模型”）？**

项目构建了从**可解析理论玩具模型**到**高维 MuJoCo 连续物理仿真**的三阶段递进实验体系，并统一在公平的 CTDE 架构、每关节对齐 PPO 信任域及参数量匹配集中式基线下，系统刻画了分布式协同网络的优势区间与失效边界。

---

## 核心实验总览

| 实验阶段 | 平台与自由度 | 异构网络拆解 | 核心对比结果（异构小模型网络 vs. 集中式大模型） | 单节点算力比 |
| --- | --- | --- | --- | ---: |
| **阶段一：LQ 耦合玩具模型（E1–E5）** | 20 维线性二次耦合控制（可调 $\kappa$） | 6 节点（五指 + 手腕），19 条解剖边 | $\kappa=1$ 时解剖图将解析协调损失从 `0.155` 降至 `0.0047`；弱/中耦合下学习 regret 优于大模型，并行 FLOPs 降至 **1/44** | **1 / 44** |
| **阶段二：Shadow Hand 灵巧手（LC / L1–L2 / S2–S3）** | MuJoCo 20-DoF 五指灵巧手 | 6 节点（拇指对掌核心 + 四指 + 手腕），19 条解剖边 | **精密合围 `LC`**：成功率 **`98.6%` vs `0.0%`**，误差 **`12.72 mm` vs `47.32 mm`**；并行推理提速 **`8.9×`**，单指锁死交叉污染降 **`84%`** | **1 / 67**（LC） |
| **阶段三：Adroit 机械臂抓放（LP）** | MuJoCo 30-DoF 机械臂 + 五指灵巧手 | 7 节点（机械臂 + 手腕 + 拇指 + 四纯触觉盲指），23 条解剖边 | **相同全局标量奖励下**：目标投递成功率 **`22.2%`（最佳 `41.7%`）vs `4.2%`**，累积回报 **`+186.0` vs `−12.5`** | **1 / 40** |

### 旗舰行为对比演示

#### 30-DoF Adroit 机械臂取料台抓方块—空中搬运—目标投递（同种子三方同屏对决）

![30-DoF Adroit 机械臂抓放三方同屏对决](project/results/pick_place/videos/Showdown_3Way_PickPlace.gif)

> 左：集中式大模型 `zhuge_liang`（`171k` 参数，全 123 维观测）；中：无通信七皮匠 `cobblers_blind`（`7×3.9k`，`C=0`）；右：解剖图协作七皮匠 `cobblers_anat_teamR`（`7×4.3k`，23 条解剖边，**与大模型使用完全相同的标量奖励**）。

#### 20-DoF Shadow Hand 分布式感知精密合围（Task `LC`）

| 协作臭皮匠（6 节点 + 解剖图，`12.0k` 总参，成功率 `98.6%`） | 诸葛亮大模型（单 `3×256` MLP，`157.7k` 参数，成功率 `0.0%`） |
| :---: | :---: |
| ![Shadow Hand 协作臭皮匠合围](project/results/sim/policy_LC_cobblers_anat.gif) | ![Shadow Hand 集中式大模型合围](project/results/sim/policy_LC_zhuge_liang.gif) |

---

## 1. 问题建模与算法架构

### 1.1 带通信代价的具身网络化 Dec-POMDP / CMDP

将连续控制系统的 $D$ 维执行器按生物力学与感官边界划分为 $N$ 个异构智能体 $i \in \{1,\dots,N\}$，每个节点仅拥有局部观测 $o_{i,t}$、受限参数预算 $|\theta_i| \le B_i$，并沿有向解剖通信图 $G=(V,E)$ 传递 $k$ 维短消息 $m_{j\to i,t}\in\mathbb{R}^k$。引入可学习边门控 $g_{ji,t}\in\{0,1\}$ 后，每步通信量为 $c_t = \sum_{(j,i)\in E} g_{ji,t}\cdot k$，优化带预算约束的 CMDP：

$$
\max_{\pi_1,\dots,\pi_N}\; J(\pi)=\mathbb{E}\!\left[\sum_t \gamma^t r_t\right]
\quad \text{s.t.}\quad
\mathbb{E}\!\left[\sum_t \gamma^t c_t\right]\le \bar{C},\quad |\theta_i|\le B_i
$$

分布式网络与集中式大模型的性能差可分解为三项竞争效应：

$$
J_{\text{net}} - J_{\text{big}} \approx
\underbrace{\Delta_{\text{est}}\!\left(N_{\text{samples}}, \{d_i\}, \{B_i\}\right)}_{\text{降维探索与局部信度收益}\ (+)}
\;-\;
\underbrace{\Delta_{\text{coord}}\!\left(\kappa, G\right)}_{\text{跨节点协调损失}\ (-)}
\;-\;
\underbrace{\lambda\, C_{\text{comm}}}_{\text{通信代价}\ (-)}
$$

### 1.2 CTDE 异构 MAPPO + 解剖图可学习门控

```mermaid
flowchart LR
    subgraph Actors["异构小模型执行网络（局部观测 + 解剖图短消息）"]
        BASE["基座节点：Arm (6 DoF) / Wrist (2 DoF)"] -- "下行广播接近与位姿信息" --> TH["对掌核心：Thumb (5 DoF)"]
        BASE -. "下行广播" .-> FG["其余四指：Index / Middle / Ring / Little"]
        TH <-- "双向对掌门控消息 g_ji" --> FG
        TH -- "上行力闭合触觉确认" --> BASE
    end
    Actors -->|"并行输出局部关节动作"| ENV["MuJoCo 物理仿真（20-DoF Shadow / 30-DoF Adroit）"]
    ENV -->|"全局状态 s_t（仅训练期）"| CRITIC["共享容量 CTDE Critic (3x256)"]
    CRITIC -->|"每执行器对齐 PPO 信任域裁剪"| Actors
    ENV -->|"实测通信量 c_t vs 预算 C_bar"| DUAL["拉格朗日对偶乘子 lambda_comm"]
    DUAL -->|"通信惩罚 -lambda * c_t"| Actors
```

- **解剖具身拆分**：
  - **Shadow Hand（20 DoF，6 节点，19 条有向边）**：`Wrist(2)` 向五指向下广播；`Thumb(5)` 作为对掌枢纽与四指双向连接；`Index(3) - Middle(3) - Ring(3) - Little(4)` 相邻手指双向连接。
  - **Adroit 机械臂 + 灵巧手（30 DoF，7 节点，23 条有向边）**：在手部基础上增加 `Arm(6)` 负责宏观搬运；`Arm/Wrist` 具备手眼视觉但不看手指触觉，`Thumb(5)` 融合近距视觉与本指触觉并向手臂上行汇报锁紧状态，`Index(4)/Middle(4)/Ring(4)/Little(5)` 仅看自身关节与 4 路指节触觉（无相机视觉，屏蔽 `target_pos` 串扰）。
- **公平对比控制**：所有方法共享相同 `3×256` Critic 容量、在线 `RunningMeanStd` 归一化与**每执行器维度对齐的 PPO 裁剪**，并均设置参数量匹配的集中式小模型基线（`central_small` / `zhuge_small`），以严格剥离“架构分解收益”与“单纯减参收益”。

---

## 2. 实验体系与核心结果

### 2.1 阶段一：线性二次（LQ）耦合玩具模型（`E1–E5`）

在 20 维动作空间中构造可解析目标 $\text{cost} = \|a - s\|^2 + \kappa\|Wa - Us\|^2$，通过 $\kappa \in [0.01, 100]$ 连续扫描跨指耦合强度（拇指权重放大 $2\times$），以相对解析最优解 $K^* = (I+\kappa W^\top W)^{-1}(I+\kappa W^\top U)$ 的归一化 regret 衡量协调效率（3 seeds × 768k 样本）。

| 耦合强度 $\kappa$ | 解析：无通信 | 解析：解剖图（19 边） | 学习：集中式大模型 (`76.3k`) | 学习：集中式小模型 (`7.9k`) | 学习：无通信网络 (`7.8k`) | 学习：解剖图网络 `k=2` (`9.1k`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.1` | `0.004` | `0.0003` | `0.040` | `0.029` | `0.018` | **`0.012`** |
| `1.0` | `0.155` | `0.0047` | `0.066` | `0.041` | `0.180` | **`0.029`** |
| `10.0` | `0.339` | `0.0038` | `0.051` | **`0.033`** | `0.426` | `0.037` |

![LQ 模型耦合强度与通信维度相图](project/results/toy/E3_phase_kappa_k.png)

- **弱耦合（$\kappa \lesssim 0.1$）**：无需通信的 6 节点小模型即可超越集中式大模型；
- **强耦合（$\kappa \ge 1$）**：无通信网络必然失效，沿解剖图仅传 $k=2$ 维消息（38 维/步）即可消除绝大多数协调损失，且并行延迟仅为大模型的 **1/44**；
- **通信定价边界**：当每维消息代价 $\lambda \ge 0.05$ 时，强耦合区（$\kappa \ge 0.32$）重新回到集中式更优；此外在单步 LQ 问题上，`central_small` 与 `dec_anat` 性能接近，说明需要高维物理动力学来进一步检验分布式架构的独特优势。

---

### 2.2 阶段二：20-DoF Shadow Dexterous Hand（`LC`、`L1–L2`、`S2–S3`）

#### (1) 旗舰任务 `LC`：分布式感知精密合围（`HandCobblersPrecisionCage-v0`）

每个回合采样物理可达的五指球面抓持目标，刻意设置**盲人摸象式分布式感知**：手腕只测深度 $p_z$、拇指只测横向 $p_x$、其余四指只测纵向 $p_y$；而集中式 `zhuge_liang` 拥有全部 81 维上帝视角。成功要求五指平均误差 `< 15 mm` 且对掌合力中心偏移 `< 10 mm`（3 seeds × 300k 步）。

![Shadow Hand 旗舰实验：臭皮匠 vs 诸葛亮](project/results/sim/plots/Flagship_Cobblers_vs_Zhuge.png)

| 方法 | 总参数量 | 单节点最大参数 | 每步通信维数 | 末端合围误差 (mm) ↓ | 合围成功率 (%) ↑ | 累积回报 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cobblers_anat`（协作臭皮匠）** | **11,990** (`1/13`) | **2,336** (**`1/67`**) | 57 | **12.72 ± 1.30** | **98.6 ± 2.4%** | **−1.27 ± 0.06** |
| `cobblers_blind`（无通信臭皮匠） | 9,896 (`1/16`) | 1,802 (`1/88`) | 0 | 14.03 ± 1.27 | 94.4 ± 4.8% | −1.29 ± 0.09 |
| `cobblers_gated_C40`（门控 CMDP） | 15,497 (`1/10`) | 3,044 (`1/52`) | 44.1 | 23.96 ± 4.94 | 16.7 ± 28.9% | −2.05 ± 0.44 |
| `zhuge_small`（参数匹配集中式） | 11,668 (`1/14`) | 11,668 | 0 | 41.03 ± 3.83 | 0.0% | −2.82 ± 0.30 |
| **`zhuge_liang`（诸葛亮 `3×256`）** | **157,736** | **157,736** | 0 | **47.32 ± 3.59** | **0.0%** | **−3.29 ± 0.19** |

#### (2) 耦合阶梯（`S1`：`L1 → L1.5 → L2`）与结构消融（`S2`）

| 任务 / 消融维度 | 异构网络表现 | 集中式大模型表现 | 关键结论 |
| --- | --- | --- | --- |
| **L1 `HandReachDense-v3`**（低耦合） | `mappo_anat`：**`10.28 mm`**（`share3f`：**`9.83 mm`**） | `central_big`：`38.79 mm` | 局部可分解任务中，异构网络精度接近集中式 **4 倍** |
| **L1.5 `HandThumbPinch-v0`**（中耦合） | `mappo_anat`：回报 `−6.23`，成功率 `33.3%` | `central_big`：回报 `−6.16`，成功率 **`43.8%`** | 解剖图收敛更快且优于全连接（`22.9%`），但共享奖励后期集中式追平 |
| **L2 `BlockRotateZDense-v1`**（高接触耦合） | `mappo_anat`：回报 `−195.47` | `central_big`：回报 **`−193.82`** | 强接触耦合 + 全局不可分解奖励下，集中式联合表征略占优 |
| **S2 手腕拆分消融**（L1） | 6-agent 手腕独立：**`10.28 mm`** | 5-agent 手腕并入小指：`27.35 mm` | 全局基座执行器（手腕）必须独立成节点 |
| **S2 同构三指共享权重**（L1） | `mappo_anat_share3f`：**`25.3k` 参数（省 33%），`9.83 mm`** | 独立六节点：`37.5k` 参数，`10.28 mm` | 食/中/无名指共享权重 + ID 既省参又提升跨指样本效率 |

#### (3) 系统级多维优势（`S3`：并行延迟、故障隔离、局部微调）

![Shadow Hand 故障隔离与局部形态适应](project/results/sim/plots/S3_fault_and_adaptation.png)

- **并行推理延迟**：6 节点并行前向延迟低至 **`0.050–0.054 ms`**，相较 `central_big`（`0.448 ms`）实现 **`8.3×–8.9×`** 实测加速。
- **单指锁死故障隔离（S3a）**：锁死任意一根手指驱动器，其余 4 根健康手指的交叉误差增量呈清晰梯度：`mappo_none`（`+0.43 mm`，降噪 **84%**）< `mappo_gated_C50`（`+1.32 mm`）< `mappo_anat`（`+1.91 mm`）< `central_big`（`+2.65 mm`，拇指锁死时牵连 `+4.61 mm`）。
- **单指形态扰动快速微调（S3b）**：对拇指执行器施加严重反向偏置扰动（`gain = −0.7, bias = +0.2`），仅微调 `~5k` 参数的拇指单节点（冻结其余 5 节点）40k 步即将总误差降至 **`24.3 mm`**，而全量微调 `158k` 的 `central_big` 误差仍高达 **`51.6 mm`**。

---

### 2.3 阶段三：30-DoF Adroit 机械臂抓放任务（`LP`）

在 30 自由度 Adroit 机械臂 + 五指灵巧手仿真环境（`AdroitCobblersPickAndPlace-v0`）中，机械臂需从远端原位出发，接近大理石台面上的金色取料台（高 `6 cm`），五指对掌抓起 `5.4 cm / 35 g` 蓝色橡胶方块，克服重力提起并送入空中半透明绿色目标球内（水平跨距 `≥ 12 cm`，3 seeds × 500k 步，100% 远端标准起点评测）。

> 物理仿真优化说明：`project/sim/pick_place_env.py` 对取料台立柱与托盘（顶面精确对齐 `z = 0.060 m`）及大理石桌面统一启用了高优先级刚性接触求解（`priority=2, solref='0.002 1', solimp='0.998 0.9998 0.0005'`），24 个评测种子网格碰撞审计确认盲皮匠与协作臭皮匠抓取离台全程穿透深度均为 **`0.00 mm`**。

![30-DoF Adroit 抓放定量对比](project/results/pick_place/plots/LP_Quantitative_Comparison.png)

| 方法 | 节点数 | 总参数量 | 单节点最大参数 | 并行 FLOPs | 累积回报 ↑ | 抓起离台率 (%) ↑ | **目标投递成功率 (%) ↑** | 终端目标误差 (cm) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cobblers_anat_teamR`（七皮匠 + 解剖通信，同标量奖励）** | **7** | **26,722** (`1/6.4`) | **4,282** (**`1/40`**) | **8,564** | **+186.0 ± 192.8**（最佳 `+332.8`） | 37.5%（最佳 `79.2%`） | **22.2 ± 21.0%**（最佳 **`41.7%`**） | **24.8 ± 2.8** |
| `cobblers_blind`（七皮匠，无通信 `C=0`） | 7 | 24,252 | 3,900 | 7,800 | **+260.9 ± 279.9**（最佳 `+523.0`） | **68.1%**（最佳 **`100.0%`**） | 8.3 ± 4.2% | 24.3 ± 2.1 |
| `cobblers_anat`（七皮匠 + 解剖通信 + 子系统奖励） | 7 | 26,722 | 4,282 | 8,564 | +176.3 ± 122.0（最佳 `+308.3`） | 59.7%（最佳 `91.7%`） | 6.9 ± 6.4% | 27.8 ± 8.1 |
| `cobblers_gated_C40`（七皮匠 + 门控 CMDP） | 7 | 31,673 | 5,248 | 10,496 | +110.4 ± 95.7（最佳 `+203.5`） | 50.0%（最佳 `75.0%`） | 5.6 ± 2.4% | 32.8 ± 10.0 |
| `zhuge_small`（参数匹配集中式） | 1 | 26,996 | 26,996 | 53,992 | −14.4 ± 18.5 | 8.3% | 1.4 ± 2.4% | 23.5 ± 1.7 |
| **`zhuge_liang`（诸葛亮大模型 `3×256`）** | **1** | **171,068** | **171,068** | **342,136** | **−12.5 ± 9.4** | **15.3%** | **4.2 ± 4.2%** | **55.1 ± 44.2** |

![30-DoF Adroit 抓放三模型同步关键帧对比](project/results/pick_place/plots/LP_Behavior_Filmstrip.png)

- **避免跨模态串扰**：集中式 `zhuge_liang` 与 `zhuge_small` 在 `123 → 30` 维全连接映射中，`target_pos` 变化直接干扰 22 维手指动作，常在接近阶段将方块撞飞（投递率仅 `4.2%` / `1.4%`）。
- **通信决定“从举起到投递”**：无通信的 `cobblers_blind` 虽能稳定抓起方块（离台率 `68.1%`，最高 `100%`），但手臂收不到手指锁紧与姿态消息，轨迹偏离目标球（投递率 `8.3%`）；加入 23 条紧凑解剖边后，**在完全相同的全局标量奖励下**，`cobblers_anat_teamR` 将投递成功率提升 **2.7 倍** 至 **`22.2%`**（最佳种子 `41.7%`，代表性种子 `[103, 109, 117]` 实现 `3/3` 全送达），单节点算力仅为大模型的 **1/40**。
- **更多高清演示视频（`project/results/pick_place/videos/`）**：
  - 双雄左右同屏对决：[SideBySide_Cobblers_vs_Zhuge.mp4](project/results/pick_place/videos/SideBySide_Cobblers_vs_Zhuge.mp4) ｜ [.gif](project/results/pick_place/videos/SideBySide_Cobblers_vs_Zhuge.gif)
  - 三方同屏对决：[Showdown_3Way_PickPlace.mp4](project/results/pick_place/videos/Showdown_3Way_PickPlace.mp4) ｜ [.gif](project/results/pick_place/videos/Showdown_3Way_PickPlace.gif)
  - 各模型双机位独立视角：[协作臭皮匠冠军 (.mp4)](project/results/pick_place/videos/Cobblers_Anat_Champion_SmallModels.mp4) · [无通信盲皮匠 (.mp4)](project/results/pick_place/videos/Cobblers_Blind_NoComm.mp4) · [门控 CMDP (.mp4)](project/results/pick_place/videos/Cobblers_Gated_SmallModels.mp4) · [诸葛亮大模型 (.mp4)](project/results/pick_place/videos/ZhugeLiang_LargeModel.mp4)

---

## 3. 核心结论：异构小模型网络的胜负边界

| 考察维度 / 任务条件 | 异构小模型网络（臭皮匠） | 集中式大模型（诸葛亮） |
| --- | --- | --- |
| **弱/中耦合或具身感官可分解（LQ 低 $\kappa$、L1、LC、LP）** | **显著胜出**：降维探索 + 屏蔽跨模态串扰，样本效率与成功率大幅领先 | 受困高维联合动作噪声与跨模态干扰 |
| **强非线性接触 + 不可分解全局奖励（L2 方块旋转）** | 存在跨指协调与信度分配瓶颈 | **略占优势**：全局联合表征更易捕捉多指接触耦合 |
| **通信定价高昂且强耦合（LQ $\lambda \ge 0.05, \kappa \ge 0.32$）** | 通信成本抵消分解收益 | **更优**（假设全局观测读取零成本） |
| **单节点算力与并行控制延迟** | **压倒性胜出**：单节点参数 `1/20–1/67`，并行推理快 **`8.8×–8.9×`** | 串行高延迟、单点算力重 |
| **单指故障隔离与局部形态微调** | **显著胜出**：交叉污染降 `84%`，仅微调 `~5k` 单节点即可快速适应 | 牵一发而动全身，微调成本高且易遗忘 |
| **解剖架构设计经验** | 全局基座（手腕/机械臂）必须独立；同构手指可共享权重；稀疏解剖图优于全连接 | — |

---

## 4. 项目结构与快速复现

### 4.1 仓库目录结构

```text
DexCollab/
├── README.md                                       # 项目总览（本文件）
└── project/
    ├── README.md                                   # 详细运行手册
    ├── environment.md                              # 软硬件环境记录
    ├── requirements.txt                            # Python 依赖清单
    ├── idea可行性分析_五指异构多智能体.md              # 理论建模与实验规划
    ├── 玩具模型实验报告.md                           # 阶段一 LQ 模型完整报告
    ├── MuJoCo灵巧手异构网络实验报告.md                # 阶段二 Shadow Hand 完整报告
    ├── 灵巧机械臂抓取搬运对比报告_臭皮匠vs诸葛亮.md      # 阶段三 Adroit 抓放完整报告
    ├── algos/
    │   ├── networks.py                             # 集中式基线、异构小模型、解剖/门控通信与 CTDE Critic
    │   └── ppo_trainer.py                          # 每关节对齐 PPO + 拉格朗日 CMDP 训练器
    ├── toy/
    │   ├── lq_env.py / analytic.py / policies.py   # LQ 耦合环境、解析最优解与策略定义
    │   └── train.py / run_experiments.py / plots.py# E1–E5 扫描与相图绘制
    ├── sim/
    │   ├── finger_partition.py / marl_wrapper.py   # Shadow Hand 6/5 节点划分与 PettingZoo 包装
    │   ├── tasks.py / run_sim_experiments.py       # L1 / L1.5 / L2 / LC 任务与训练脚本
    │   ├── eval_s3.py / plot_sim.py                # S3 算力/故障/适应性评测与绘图
    │   ├── pick_place_env.py                       # 30-DoF Adroit 取料台抓放环境（LP）
    │   ├── run_pick_place.py                       # LP 6 方法 × 3 种子训练脚本
    │   └── render_pick_place.py                    # LP 高清视频、GIF、关键帧与定量图导出
    └── results/
        ├── toy/                                    # LQ 实验 CSV 与相图
        ├── sim/                                    # Shadow Hand 日志、检查点、图表与 GIF
        └── pick_place/                             # Adroit 抓放日志、检查点、图表与 MP4/GIF
```

### 4.2 环境安装（Windows / Python 3.10 + MuJoCo 3.17）

```powershell
cd project
conda create -n handmarl python=3.10 -y
conda activate handmarl
python -m pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
# 如需导出 H.264 MP4 视频：
python -m pip install "imageio[ffmpeg]==2.38.0"
```

### 4.3 环境自检与实验复现

所有命令在 `project/` 目录下执行：

```powershell
# 1. 多智能体接口与 Shadow Hand 冒烟检查
python -m sim.marl_wrapper
python sim/smoke_handreach.py

# 2. 阶段一：LQ 玩具模型全套实验（E1–E5）
python toy/run_experiments.py --exp all --workers 4

# 3. 阶段二：Shadow Hand 耦合阶梯（L1/L1.5/L2）、旗舰合围（LC）及 S3 评测
python sim/run_sim_experiments.py --suite all --workers 4
python sim/run_sim_experiments.py --suite LC --workers 4
python sim/eval_s3.py
python sim/plot_sim.py

# 4. 阶段三：30-DoF Adroit 机械臂抓放（LP）训练与全套视频/图表导出
python sim/run_pick_place.py --mode full --workers 4
python sim/render_pick_place.py
```

> 详细实验推导、超参设定与单任务分析请查阅各阶段独立报告：[理论与可行性分析](project/idea可行性分析_五指异构多智能体.md) · [LQ 玩具模型报告](project/玩具模型实验报告.md) · [Shadow Hand 实验报告](project/MuJoCo灵巧手异构网络实验报告.md) · [Adroit 抓放对比报告](project/灵巧机械臂抓取搬运对比报告_臭皮匠vs诸葛亮.md) · [运行手册](project/README.md)。
