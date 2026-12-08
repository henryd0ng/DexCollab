# SI252 Reinforcement Learning — Project Proposal

> **Course**: SI252 Reinforcement Learning: Networked Model Collaboration  
> **Submission Deadline**: December 13, 2026, 22:59  

---

## Project Title

**DexCollab: Communication Topology, Implicit Contact Channels, and Fault Tolerance in Decentralized Multi-Finger Control**

## Team Members *(Please Fill In)*

| Name | Student ID | Email | Planned Contributions |
| :--- | :--- | :--- | :--- |
| `[Member 1 Name]` | `[Student ID]` | `[Email]` | Problem formulation, mathematical modeling & proofs, experimental design & report |
| `[Member 2 Name]` | `[Student ID]` | `[Email]` | Simulation infrastructure, multi-agent RL implementation, visualization & slides |
| *(Optional)* `[Member 3 Name]` | `[Student ID]` | `[Email]` | *(Optional)* |

---

## 1. Motivation & Core Research Questions

The central question of the SI252 project is: *given a network of heterogeneous small models with limited per-model computational budgets and communication cost constraints, under what conditions can the network match or outperform a single large model across multiple performance measures?*

We study this question from **first principles** in high-dimensional robotic manipulation using the industry-standard **24-DoF Shadow Dexterous Hand** (20 actuators, 92 continuous native touch sensors, official 25 Hz control in MuJoCo via `gymnasium-robotics`). Rather than splitting policies along arbitrary task labels or relying on reduced-order toy environments, a multi-fingered hand is *physically* a distributed dynamical system composed of heterogeneous digits coupled through kinematic chains, local tactile sensing, and shared object contact.

Crucially, we begin from an **honest information-theoretic premise**: by the Data-Processing Inequality, a centralized monolithic policy observing the full hand state is an expressivity upper bound. We therefore enforce a **strict zero-shortcut protocol**—no artificial down-clocking of the monolithic model, no injected synthetic sensor delays, and identical 25 Hz MuJoCo physics for all methods—and formulate **three sharp, falsifiable research questions**:

- **RQ1 (Communication Topology & Bandwidth Efficiency — H1)**: Under strict per-node compute budgets (6 small heterogeneous controllers vs. 1 large monolithic brain), how does manipulation success scale with communication graph topology and explicit per-step bandwidth (0, 5, vs. 15 undirected edges)? Specifically, can 5-edge hub-centered star topologies (`Thumb-Star`, `Palm-Hub-Star`) approach the 15-edge complete graph at **one-third of the bandwidth**, outperform equal-bandwidth chains (`Adjacent-Chain`), and exhibit **geometry-dependent centrality** across distinct objects (flat-face `BlockRotateZ` vs. curved `EggRotate`)?
- **RQ2 (Physical Contact as an Implicit Communication Channel — H2)**: Because fingers physically interact through the manipulated object and feel resulting forces through 92 native touch sensors, how much cross-finger coordination is transmitted *implicitly through contact and object motion (stigmergy)* rather than explicit message passing? How does the value of explicit communication change when global object/goal visibility is restricted to the Palm-Wrist Hub or when tactile channels are masked?
- **RQ3 (Zero-Shot Fault Tolerance — H3)**: When unseen single-finger failures occur at deployment—specifically local tactile sensor noise, sensor dropout, or finger actuator lock—does a sparse decentralized network isolate faults more effectively than a monolithic MLP, and under what fault regimes can a sparse small-model network **outperform the monolithic model in both retention ratio and absolute success**?

---

## 2. Methodology

### 2.1 First-Principles 6-Agent Anatomical Decomposition
We map the official MuJoCo Shadow Hand XML programmatically—with 100% coverage and zero overlap across all 24 joints, 20 actuators, and 92 continuous touch sensors—into **6 physically heterogeneous small agents**:

| Agent ID | Anatomical Node | Actuators | Native Touch Channels | Biomechanical Role |
| :---: | :--- | :---: | :---: | :--- |
| 0 | **Thumb (TH)** | 5 | 15 | Opposition anchor & primary torque pivot |
| 1 | **Index Finger (FF)** | 3 | 17 | Precision pinching & face rotation |
| 2 | **Middle Finger (MF)** | 3 | 17 | Primary finger-gaiting driver |
| 3 | **Ring Finger (RF)** | 3 | 17 | Lateral stabilization & torque balance |
| 4 | **Little Finger (LF)** | 4 | 18 | Edge support & slip prevention |
| 5 | **Palm-Wrist Hub (PW)** | 2 | 8 | Global base orientation & palm cradling |
| **Total** | **6 Heterogeneous Nodes** | **20** | **92** | Full 24-DoF Shadow Dexterous Hand |

### 2.2 Mathematical Modeling: Networked Dec-POMDP over Graph $G$
We model multi-finger control as a discounted goal-conditioned **Networked Dec-POMDP** over an undirected communication graph $G = (\mathcal{V}, E)$ with $|\mathcal{V}| = 6$:
$$\mathcal{M}(G) = \big(\mathcal{V}, E, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{V}}, \{\mathcal{O}_i\}_{i \in \mathcal{V}}, P, R, \mathcal{G}_{\text{goal}}, \gamma\big).$$
- **Message Passing & Explicit Bandwidth Cost**: Each node encodes its local observation via a lightweight private encoder (`64×64`), transmits a compact message $m_{j \to i} \in \mathbb{R}^{d_{\text{msg}}}$ ($d_{\text{msg}} = 16$ FP32 scalars) along each active edge $(i,j) \in E$, aggregates neighbor messages, and outputs its local actuator distribution via a lightweight head (`64`). Explicit per-step bandwidth is measured directly as $B_{\text{bw}}(G) = 2|E| \cdot d_{\text{msg}}$ scalars/step ($0$, $160$, or $480$ FP32 scalars/step; $0$, $5{,}120$, or $15{,}360$ bits/step).
- **Controlled Architecture & Topology Suite (6 Models)**:
  1. `Monolithic-MLP`: Centralized upper bound (`256×256×256`, ~184k params, global observation).
  2. `Full-Graph-GNN`: Complete graph $K_6$ (**15 edges**, 480 scalars/step, max ~14k params/node) — critical **architectural control** separating graph inductive bias from communication restriction.
  3. `Thumb-Star`: Star centered at Thumb (**5 edges**, 160 scalars/step — 1/3 bandwidth).
  4. `Palm-Hub-Star`: Star centered at Palm-Wrist Hub (**5 edges**, 160 scalars/step — 1/3 bandwidth).
  5. `Adjacent-Chain`: Anatomical adjacency chain `PW–TH–FF–MF–RF–LF` (**5 edges**, 160 scalars/step — equal-edge topological control).
  6. `No-Comm`: Disconnected graph (**0 edges**, 0 explicit bandwidth — pure implicit contact baseline).
- **Two Information Visibility Regimes**:
  - *Regime S (Shared Object & Goal)*: All 6 nodes receive local proprioception, local touch, shared object pose, and desired goal.
  - *Regime H (Hub-Only Vision)*: Only the Palm-Wrist Hub observes object pose and desired goal; the 5 finger nodes observe strictly local joints and local touch, forcing task intent to propagate through $G$.

### 2.3 Training Algorithm & Strict Isolation Enforcement
- **CTDE Off-Policy SAC + Future HER ($k=4$)**: Because 20-DoF in-hand rotation is a hard sparse-reward `GoalEnv`, all architectures are trained with identical off-policy **Soft Actor-Critic (SAC)** paired with **Hindsight Experience Replay (HER)** under Centralized Training with Decentralized Execution (CTDE). A centralized Twin-Q Critic resolves multi-finger credit assignment during training and is completely discarded at deployment.
- **Exact Zero-Leakage Guarantee**: We enforce decentralization structurally and verify via automated PyTorch autograd Jacobian tests that $\|\partial a_i / \partial o_j\| = 0$ identically whenever node $j$ is outside node $i$'s $h$-hop graph neighborhood.

### 2.4 Theoretical Analysis Plan
We derive two formal propositions linking information structure and graph topology directly to empirical measurements:
1. **Proposition 1 (Information-Theoretic Return Loss under Restricted Graphs)**: Combining the Performance Difference Lemma, Pinsker's inequality, and the KL chain rule, we bound the discounted return gap $|J(\mu) - J(\nu)|$ between a centralized teacher $\mu$ and a decentralized graph policy $\nu$ in terms of action coupling $C$, **conditional mutual information of missing observations $\sum_i I(A_i; X \mid Z_i)$**, and local approximation error $\eta(\nu)$:
   $$|J(\mu) - J(\nu)| \;\le\; \frac{2R}{(1-\gamma)^2}\sqrt{\frac{C + \sum_i I(A_i; X \mid Z_i) + \eta(\nu)}{2}}.$$
   By the chain rule of mutual information, any physical contact statistic $T$ (local touch or shared object motion) reduces missing information by $I(A_i; T \mid Z_i) \ge 0$ (formalizing **RQ2**), while star hubs retain high-centrality 1-hop information at $O(|\mathcal{V}|)$ bandwidth (**RQ1**).
2. **Proposition 2 ($h$-Hop Fault Isolation & Closed-Loop Lipschitz Degradation Bound)**: We prove that under $h$-round message passing, any finite private observation perturbation $\delta$ at node $k$ induces **identically zero immediate action error** on all nodes with $\mathrm{dist}_G(k, i) > h$, bounding off-source perturbation strictly within the $h$-hop neighborhood and yielding a closed-loop discounted value degradation bound via Lipschitz dynamics (**RQ3**). We empirically calibrate this bound by computing exact private-input Jacobian block norms $\|J_{i,k}\|_F$ across real rollout states.

---

## 3. Key Innovations & Differentiation from Prior Work

Compared to prior modular/multi-agent robotic control works—such as `MaMuJoCo` (fixed observation-radius joint splits), `Bi-DexHands` (unconstrained multi-agent benchmarks), and `SMP` (homogeneous limb message passing)—our project introduces **four distinct contributions**:

1. **Anatomically Faithful 6-Node Decomposition with 92 Native Touch Sensors**: We partition a commercial-grade 24-DoF Shadow Hand strictly along its physical actuator and tactile anatomy (including separating the global Palm-Wrist Hub from all five digits), achieving a **13× per-node parameter and FLOPs reduction** (14k vs. 184k params) while keeping total network parameters under half of the monolithic baseline.
2. **Rigorous Separation of Architecture, Explicit Bandwidth, and Implicit Contact Channels**: By introducing `Full-Graph-GNN` alongside `Monolithic-MLP`, contrasting `Regime S` vs. `Regime H` and tactile masking, and testing two distinct contact geometries (`BlockRotateZ` flat-face opposition vs. `EggRotate` curved rolling), we cleanly isolate *what* drives performance rather than conflating graph inductive bias with communication constraints.
3. **Theory-Grounded Fault-Tolerance Analysis with Exact Jacobian Calibration**: Rather than treating robustness as an ad-hoc empirical check, we connect our $h$-hop Lipschitz isolation theorem directly to measured 6×6 private-input Jacobian sensitivity matrices and zero-shot single-finger fault stress tests (tactile noise, tactile dropout, actuator lock), pinpointing the exact physical regime where sparse decentralized small-model networks outperform a monolithic model in **absolute task success**.
4. **Zero-Shortcut Scientific Protocol**: Every model competes on identical 25 Hz MuJoCo physics, equal training interaction budgets (1M steps/run across multiple seeds), unified frozen deterministic evaluation, and transparent multi-metric accounting (success rate, sample efficiency AUC, per-node & total parameters/FLOPs, bandwidth in bits/step, wall-clock latency, and zero-shot fault retention).

---

## 4. Experimental Evaluation Plan & Multi-Metric Scope

| Experiment Pillar | Target Question | Setup & Controls | Key Performance Measures |
| :--- | :--- | :--- | :--- |
| **Exp 1: Core Topology Matrix** | RQ1 (H1) | `BlockRotateZ` (Regime S, 6 models × 3 seeds, 1M steps each, 25 Hz) | Terminal success rate, validation AUC (sample efficiency), bandwidth (bits/step), max-node/total params & FLOPs, GPU latency |
| **Exp 2: Visibility & Tactile Ablation** | RQ2 (H2) | `Regime S` vs. `Regime H` (Hub-Only) vs. `S-masked` (zeroed touch) | Full-minus-NoComm gap shift (diff-in-diff), local tactile predictive probes |
| **Exp 3: Zero-Shot Fault Stress Suite** | RQ3 (H3) | Frozen Regime S policies under single-finger actuator lock, tactile noise ($\sigma \in \{0.5, 1, 2\}$), and tactile dropout | Absolute fault success, healthy retention ratio, measured 6×6 private-input Jacobian block norms |
| **Exp 4: Cross-Geometry Generalization** | RQ1 & RQ2 | `EggRotate` (curved rolling geometry, 6 models × 3 seeds) | Topology ranking stability & hub-centrality shift (`Thumb-Star` vs. `Palm-Hub-Star`) |

---

## 5. Project Schedule

- **By Dec 13, 2026 (22:59)**: Finalize team roster and submit Project Proposal.
- **Dec 14 – Dec 27, 2026**: Complete full multi-seed training, unified frozen re-evaluation, zero-shot fault tolerance stress tests, theory calibration, and figure generation.
- **Dec 28, 2026 – Jan 10, 2027 (22:59)**: Write final technical report (LaTeX), prepare 10–20 presentation slides with clear individual contribution breakdown, audit repository reproducibility, and submit final deliverables.
