# Theoretical Analysis Notes (`DexCollab`)

This document tracks the formal mathematical definitions, assumptions, and proofs for the Theory section of the SI252 report.

---

## 1. Formal Setup: Factored Concurrent Manipulation CMDP

Consider a discounted MDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ parameterized by a concurrent task pair $g = (g_1, g_2) \in \mathcal{G}_1 \times \mathcal{G}_2$ with $|\mathcal{G}_1| = K_1$ (hold variants) and $|\mathcal{G}_2| = K_2$ (downstream action variants).

- **Factorized Action Space**: $\mathcal{A} = \prod_{i=1}^M \mathcal{A}_i$ over $M$ fingers (or finger subgroups).
- **Ownership Mask**: $m_t \in \{0, 1\}^M$ partitions the fingers into a holding set $\mathcal{I}_{\text{hold}}(m_t) = \{i : m_{t,i} = 1\}$ and an action set $\mathcal{I}_{\text{act}}(m_t) = \{i : m_{t,i} = 0\}$.
- **Networked Small Policies**:
  - $\pi_{\text{hold}}(a^{\text{hold}} \mid o^{\text{hold}}, z_t, g_1)$ with compute budget $C_{\text{hold}} \le C_{\text{small}}$,
  - $\pi_{\text{act}}(a^{\text{act}} \mid o^{\text{act}}, z_t, g_2)$ with compute budget $C_{\text{act}} \le C_{\text{small}}$,
  - $\pi_{\text{comm}}(u_t \mid h_t) \in \{0, 1\}$ with cost $c(u_t) = c_{\text{comm}} \cdot u_t$ and budget $B_{\text{comm}}$, where $z_t = \phi(s_t)$ if $u_t = 1$ else $\varnothing$.
- **Monolithic Large Policy**:
  - $\pi_{\text{mono}}(a \mid s, g_1, g_2)$ with compute budget $C_{\text{large}} \gg C_{\text{small}}$, zero internal communication cost, and per-step inference latency $\Delta t_{\text{large}} > \Delta t_{\text{small}}$.

---

## 2. Core Assumptions

- **Assumption 1 (Bounded Rewards)**: $|R(s, a; g)| \le R_{\max}$ for all $(s, a, g)$.
- **Assumption 2 ($\epsilon$-Weak Cross-Role Physical Coupling)**: Given valid ownership mask $m$, the transition kernel of the holding subsystem exhibits bounded sensitivity to unobserved variations in the free-finger action subspace:
  $$\sup_{s, a^{\text{hold}}, a^{\text{act}}, \bar{a}^{\text{act}}} \big\| P_{\text{hold}}(\cdot \mid s, a^{\text{hold}}, a^{\text{act}}) - P_{\text{hold}}(\cdot \mid s, a^{\text{hold}}, \bar{a}^{\text{act}}) \big\|_{\mathrm{TV}} \le \epsilon.$$
  *(Symmetric bound applies to $P_{\text{act}}$.)*
- **Assumption 3 (Lipschitz Dynamics & Latency Drift)**: Under action execution latency $\Delta t$, zero-order hold causes state drift bounded by $L_f \Delta t$, inducing a value degradation $\mathcal{E}_{\text{lat}}(\Delta t) \propto \frac{L_V L_f \Delta t}{1 - \gamma}$.

---

## 3. Proposition 1 — Error Decomposition (To Be Proved in Week 1)

**Goal**: Apply the **Performance Difference Lemma (PDL)** and **Simulation Lemma** to bound the suboptimality gap $V^* - V^{\pi}$ for both architectures:
1. **Modular Network (`DexCollab`)**:
   $$V^* - V^{\pi_{\text{net}}} \le \mathcal{E}_{\text{stat}}(K_1 + K_2, D) + \frac{2 \gamma R_{\max}}{(1-\gamma)^2}(1 - p)\epsilon + \mathcal{E}_{\text{lat}}(\Delta t_{\text{small}}),$$
   where $p = (1-\gamma)\mathbb{E}[\sum_t \gamma^t u_t]$ is the discounted communication frequency.
2. **Monolithic Policy**:
   $$V^* - V^{\pi_{\text{mono}}} \text{ scales with } \mathcal{E}_{\text{stat}}(K_1 K_2, D) + \mathcal{E}_{\text{lat}}(\Delta t_{\text{large}}).$$

**Proof Outline**:
- Step 1: Decompose $V^* - V^{\pi_{\text{net}}} = (V^* - V^{\pi_{\text{net}}^*}) + (V^{\pi_{\text{net}}^*} - V^{\pi_{\text{net}}})$ into structural decoupling error + statistical estimation error.
- Step 2: Use TV distance bound on the one-step transition discrepancy when $u_t = 0$ (no cross-role state exchange) vs. $u_t = 1$ (exact coupling state synced).
- Step 3: Telescope over $t=0 \dots \infty$ via PDL to obtain the $\frac{2\gamma R_{\max}}{(1-\gamma)^2}(1-p)\epsilon$ term.
- Step 4: Contrast finite-sample covering number / Rademacher complexity of fitting $K_1 + K_2$ factorized subtasks vs. $K_1 K_2$ joint tasks.

---

## 4. Proposition 2 — Phase-Transition Dominance Condition (To Be Proved in Week 1)

Define net utility under communication pricing $\lambda > 0$:
$$U(\pi) = J_R(\pi) - \lambda J_C(\pi).$$
Optimize over communication rate $p \in [0, 1]$ (or constrained by $p \le \frac{(1-\gamma)B_{\text{comm}}}{c_{\text{comm}}}$) to derive the explicit critical boundary $(\epsilon^*, c_{\text{comm}}^*)$ separating:
- **Regime I (Modular Wins)**: High combinatorial diversity $K_1 K_2$, moderate/low coupling $\epsilon < \epsilon^*$, affordable communication $c_{\text{comm}} < c^*$.
- **Regime II (Monolithic Wins)**: Strong full-hand coupling $\epsilon > \epsilon^*$ (no redundant fingers available) or prohibitive communication cost $c_{\text{comm}} > c^*$.
