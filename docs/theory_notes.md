# Theoretical Analysis Notes (`DexCollab` — Route B)

This document tracks the formal mathematical setup, assumptions, and proofs for the Theory section of the SI252 report (to be completed and empirically calibrated in Milestone B4).

---

## 1. Formal Setup: Networked Dec-POMDP over Communication Graph $G$

Consider the 6-agent dexterous hand control problem as a discounted goal-conditioned Networked Dec-POMDP:
$$\mathcal{M}(G) = \big(\mathcal{V}, E, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{V}}, \{\mathcal{O}_i\}_{i \in \mathcal{V}}, P, R, \mathcal{G}_{\text{goal}}, \gamma\big),$$
where $\mathcal{V} = \{0, 1, 2, 3, 4, 5\}$ corresponds to `{Thumb, FF, MF, RF, LF, Palm-Wrist Hub}` with actuator dimensions $(5, 3, 3, 3, 4, 2)$ summing to $20$.

- **Graph Structure**: $G = (\mathcal{V}, E)$ is an undirected communication graph; $\mathcal{N}_G(i) = \{j : (i,j) \in E\}$ denotes the neighbors of agent $i$. The complete graph is $K_6$ ($|E| = 15$); the disconnected graph is $G_\emptyset$ ($|E| = 0$).
- **Information Regimes**:
  - *Regime S (Shared Object/Goal)*: $o_{t,i} = (q_{t,i}, \dot{q}_{t,i}, \tau_{t,i}^{\text{touch}}, x_t^{\text{obj}}, g)$.
  - *Regime H (Hub-Only Vision)*: $o_{t,5} = (q_{t,5}, \dot{q}_{t,5}, \tau_{t,5}^{\text{touch}}, x_t^{\text{obj}}, g)$, while for $i \in \{0,\dots,4\}$, $o_{t,i} = (q_{t,i}, \dot{q}_{t,i}, \tau_{t,i}^{\text{touch}})$.
- **Local Information Set**: Under 1-round message passing on $G$, agent $i$'s effective decision information is $I_i(G) = (o_{t,i}, \{m_{t, j \to i}\}_{j \in \mathcal{N}_G(i)})$.
- **Bandwidth Cost**: With message dimension $d_{\text{msg}}$ and edge activation probabilities $p_{ij} \in [0, 1]$, per-step explicit bandwidth is
  $$B_{\text{bw}}(G) = \sum_{(i, j) \in E} 2 \cdot d_{\text{msg}} \cdot p_{ij}.$$
- **Information-Theoretic Upper Bound**: By the Data-Processing Inequality, any decentralized policy class over $G \subseteq K_6$ has $I_i(G) \subseteq s_t$, hence $V^*(G) \le V^*(K_6) \le V^*_{\text{centralized}}$. Any advantage of decentralized policies must therefore stem from **optimizability / sample efficiency, inductive bias, fault tolerance, or bandwidth–performance Pareto efficiency**.

---

## 2. Proposition 1 — Value Loss of Missing Edges & Implicit Contact Channels (H1 & H2)

**Statement (To Be Proved Rigorously in Milestone B4)**:
Assume bounded rewards $|R(s, \mathbf{a}, g)| \le R_{\max}$ and let $\pi^*$ be an optimal centralized policy (on $K_6$) with induced discounted state-occupancy measure $d^{\pi^*}$. Consider projecting $\pi^*$ onto the best decentralized policy class measurable w.r.t. local information sets $\{I_i(G)\}_{i \in \mathcal{V}}$. Then:
$$V^*(K_6) - V^*(G) \;\le\; \frac{2 \gamma R_{\max}}{(1 - \gamma)^2} \sum_{i \in \mathcal{V}} \mathbb{E}_{d^{\pi^*}}\!\left[\sqrt{\frac{1}{2}\, I\!\left(a_i^*;\; \mathbf{o}_{-\mathcal{N}_G(i)} \;\middle|\; I_i(G)\right)}\right] \quad \text{(via PDL + Pinsker)}.$$

**Key Consequences Connecting to H1 & H2**:
1. **Contact as an Implicit Channel (H2)**: Because object dynamics $x_{t}^{\text{obj}}$ and local tactile readings $\tau_{t,i}^{\text{touch}}$ physically integrate forces from other fingers $\mathbf{a}_{-i}$, conditioning on $(x_t^{\text{obj}}, \tau_{t,i}^{\text{touch}})$ in Regime S reduces the conditional mutual information $I(a_i^*; \mathbf{o}_{-i} \mid o_i)$—explaining why `No-Comm` can retain substantial performance via stigmergy, and why ablating touch sensors or moving to Regime H strictly increases the conditional mutual information gap.
2. **Star-Topology Centrality (H1)**: In opposition-dominated in-hand rotation (`BlockRotateZ`), cross-finger coordination is dominated by couplings through the Thumb and Palm-Wrist Hub. Retaining edges incident to a high-centrality hub captures most of the mutual information at $O(|\mathcal{V}|)$ bandwidth ($5$ edges) vs. $O(|\mathcal{V}|^2)$ ($15$ edges).

---

## 3. Proposition 2 — Fault-Propagation Lipschitz Bound under Zero-Shot Local Faults (H3)

**Statement (To Be Proved Rigorously in Milestone B4)**:
Suppose at deployment a single node $k \in \mathcal{V}$ suffers an unseen observation/tactile corruption $\delta o_k$ (or actuator fault $\delta a_k$ reflected in state error). Let $\pi$ be a deployed deterministic policy with per-step state-transition Lipschitz constant $L_P$ and reward Lipschitz constant $L_R$.
- For a **1-hop sparse graph policy** $\pi_G$, the immediate policy-output perturbation on non-neighbor nodes $i \notin \{k\} \cup \mathcal{N}_G(k)$ satisfies:
  $$\frac{\partial \pi_{G, i}}{\partial o_k} \equiv \mathbf{0} \implies \|\delta a_i^{\text{direct}}\| = 0 \quad \forall\, i \notin \{k\} \cup \mathcal{N}_G(k).$$
  The total immediate action perturbation vector is bounded strictly by the local neighborhood Jacobian norm $\sum_{i \in \{k\} \cup \mathcal{N}_G(k)} L_{i \leftarrow k} \|\delta o_k\|$.
- For **`Monolithic-MLP`**, the first linear layer couples $o_k$ globally into all hidden units and all 20 action dimensions, yielding a dense perturbation $\sum_{i \in \mathcal{V}} L^{\text{mono}}_{i \leftarrow k} \|\delta o_k\|$.

Under bounded environment sensitivity, sparse graphs isolate zero-shot local sensor faults to a bounded graph radius, yielding a tighter bound on single-step and discounted value degradation (empirically verified via exact Jacobian norms $\|\partial a_i / \partial o_k\|_F$ and zero-shot fault retention curves in Milestone B4).
