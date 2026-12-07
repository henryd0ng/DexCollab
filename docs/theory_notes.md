# Information loss, physical contact and fault propagation

## Model and notation

The thumb, index, middle, ring and little fingers and the palm–wrist hub control $(5,3,3,3,4,2)$ actuators respectively. At each 40 ms control step node $i$ sees its joint angles, joint velocities and local touch channels. In Regime S each node also sees object pose and goal. In Regime H only the hub sees them. With $h$ synchronous message rounds, $Z_i$ denotes everything available to node $i$ when choosing its action. For the B3 networks $h=1$ and a directed edge carries 16 FP32 scalars each step. The complete graph uses 480 scalars per step, either star and the chain use 160, and No-Comm uses zero.

Let $X$ be the full decision history, including observations and goal, or a sufficient Markov augmentation of that history. Each $Z_i$ is a measurable function of $X$ for fixed message encoders. We use the unnormalized discounted return $J(\pi)=\mathbb E_\pi\sum_{t\ge0}\gamma^t r_t$. An episodic horizon can be represented by augmenting the state with the clock and absorbing after the horizon. The reported empirical metric is the separate, official terminal success indicator.

## Proposition 1. Return loss under a restricted communication graph

Let $\mu$ be a centralized stochastic teacher, $0\le\gamma<1$, and $|r|\le R$. Use the common reset law and teacher occupancy $d^\mu=(1-\gamma)\sum_{t\ge0}\gamma^t\mathcal L_\mu(X_t)$. Below, random variables $(X,A)$ follow $d^\mu(dx)\mu(da\mid x)$. Use regular conditional laws on the Euclidean observation and action spaces. Write $\mu_i(\cdot\mid X)$ for a marginal of the teacher's joint action, $p_i(\cdot\mid Z_i)$ for its conditional distribution given local information, and
$$
C=\mathbb E_X D_{\rm KL}\!\left(\mu(\cdot\mid X)\,\middle\|\,\prod_i\mu_i(\cdot\mid X)\right).
$$
A graph actor using independent local action noise has a joint kernel $\nu=\prod_i\nu_i(\cdot\mid Z_i)$. For any such feasible kernel, define its approximation error $\eta(\nu)=\sum_i\mathbb E_{Z_i}D_{\rm KL}(p_i\|\nu_i)$. With natural logarithms,
$$
|J(\mu)-J(\nu)|\le
\frac{2R}{(1-\gamma)^2}
\sqrt{\frac{C+\sum_i I(A_i;X\mid Z_i)+\eta(\nu)}{2}} .
$$
If the teacher is optimal in the larger class, this also bounds its advantage over the best feasible graph policy for any choice of $\nu$. Under conditional independence of the teacher's action blocks, $C=0$. A class containing the conditional marginal projections admits $\nu_i=p_i$ and $\eta=0$. Squashed Gaussian heads with fixed mean aggregation need not realize these projections. Deterministic continuous-action teachers can give infinite KL.

**Proof.** Let $Q^\nu(X,A)$ be the expected discounted return after taking $A$ then following $\nu$. It satisfies $|Q^\nu|\le R/(1-\gamma)$. Sum the discounted one-step advantages of $\nu$ along a trajectory of $\mu$. The terms $\gamma V^\nu(X_{t+1})-V^\nu(X_t)$ telescope, and the bounded discounted tail vanishes. Hence
$$
J(\mu)-J(\nu)=\frac{1}{1-\gamma}\mathbb E_{d^\mu}
\left[\int Q^\nu(X,a)(\mu-\nu)(da\mid X)\right].
$$
Using total variation in the supremum-over-events convention, the absolute integral is at most $2\|Q^\nu\|_\infty\,{\rm TV}(\mu,\nu)$. Pinsker's inequality at each $X$, followed by Jensen's inequality, bounds the mean TV by $\sqrt{\mathbb E_X D_{\rm KL}(\mu\|\nu)/2}$. The immediate reward can depend on the action, so this argument also covers $\gamma=0$. The performance difference identity is given in [Agarwal et al., Lemma 2](https://www.jmlr.org/papers/volume22/19-736/19-736.pdf).

To evaluate the expected KL, insert $\prod_i\mu_i(A_i\mid X)$ and $\prod_i p_i(A_i\mid Z_i)$ into its log likelihood ratio. The three resulting expectations are $C$, $\sum_i I(A_i;X\mid Z_i)$ and $\eta(\nu)$ respectively. The middle equality follows because conditioning on $X$ already determines every $Z_i$. This proves the claim when the divergences are finite. Infinite right-hand side terms give a vacuous bound. The conditional divergence identities follow from the [MIT information theory notes, chapter 2](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/).

**Connection to H1 and H2.** A missing observation, a compressed received message and a missing edge can all leave decision-relevant information in $X$ after conditioning on $Z_i$. Comparisons are sharpest for nested information sets on one fixed teacher distribution. If the graph or a sensor supplies an extra statistic $T=f(X)$ while preserving $Z_i$, the chain rule gives
$$
I(A_i;X\mid Z_i)-I(A_i;X\mid Z_i,T)=I(A_i;T\mid Z_i)\ge0.
$$
The reduction is strict only when the new statistic carries additional information about the teacher action. Local tactile forces and shared object pose carry the physical consequences of earlier interactions and are candidates for $T$. Stars retain one-hop access to a shared hub at one third of the complete-graph bandwidth. Quantifying their retained information requires the observation law, weights and task. Fixed-width aggregation and separate training change both the representation and occupancy. An ideal complete graph can emulate a subgraph when its policy class can ignore particular edges. The trained mean-aggregation architectures have no such ordering guarantee.

## Corollary 1.1. First-Order Missing-Edge Cut-Energy Approximation

Fix a healthy-state law and a differentiable centralized deterministic action $f(u)=\tanh(m(u))$ at the Gaussian mean (not the expectation of the squashed distribution), with $u$ expressed in each frozen teacher's training-standard-deviation coordinates **before** the normalizer's clamp. Shared object/goal coordinates stay fixed. Let $J_{ij}=\partial f_i/\partial u_j$ contain all of node $j$'s private joint, velocity and tactile coordinates, and define
$$
M_{ij}=\sqrt{\mathbb E\|J_{ij}\|_F^2},\quad
L_{\rm cut}(G)=\sum_{i\ne j:(i,j)\notin E} M_{ij}^2,\quad
L_{\rm cut,1}(G)=\sum_{i\ne j:(i,j)\notin E} M_{ij}.
$$
Rows are action recipients and columns are observation sources. Each undirected missing link contributes both directions. Self-dependence is excluded. For one message round, let $\epsilon_j$ (recipient-local shorthand for $\epsilon_{j\mid i}$) denote an unavailable private-feature residual after conditioning on available information. Locally,
$$
e_i=\sum_{j\notin\mathcal N_G(i)\cup\{i\}}J_{ij}\epsilon_j+o(\|\epsilon\|).
$$
Freeze $J$ at each local reference state. If residuals conditional on that reference (and hence on $J$) have zero mean, cross-node zero covariance, and covariance $\varepsilon^2 I$ within each block, the first-order squared error satisfies
$$
\mathbb E\sum_i\|e_i\|^2=\varepsilon^2 L_{\rm cut}(G)+o(\varepsilon^2).
$$
Apply this conditional identity at each reference and then average over reference states. This follows by expanding the square: cross terms vanish and $\mathbb E\|J_{ij}\epsilon_j\|^2=\varepsilon^2\operatorname{tr}(J_{ij}J_{ij}^{\mathsf T})$. More generally the first-order expression is $\sum_i\operatorname{tr}(J_{i,U_i}\Sigma_{U_i\mid Z_i}J_{i,U_i}^{\mathsf T})$; covariance bounded by $\varepsilon^2 I$ yields an upper bound. Conditioning moments only on $Z_i$ does not suffice when the random Jacobian and residual correlate. Marginal standardization alone does **not** whiten conditional residuals. The unweighted cut is therefore a declared surrogate on real contact trajectories, not an exact estimate of conditional mutual information or native success. The L1 version is a magnitude diagnostic, not an alternative squared-error identity.

For a Gaussian teacher with locally constant covariance, pre-tanh mean error contributes a covariance-weighted quadratic term to KL. With unit covariance this is half the pre-tanh squared-error term. T1 differentiates the **post-tanh** deterministic action for continuity with Phase 1; its cut energy is not numerically equal to that pre-tanh KL. Mean aggregation, compressed 16-dimensional messages, nonlinear contacts, different learned weights and changed occupancies also prevent a theorem ordering separately trained policies by this scalar. ReLU/clamp networks admit this argument almost everywhere, away from their boundaries.

For five undirected links with connectivity required, set $W_{ij}=M_{ij}^2+M_{ji}^2$. Total off-diagonal energy is constant, so minimizing the cut is equivalent to maximizing retained $\sum_{\{i,j\}\in E}W_{ij}$. Every connected six-node five-edge graph is a tree. Deterministic Kruskal selection (descending energy, then lexicographic endpoints for ties) thus attains the minimum cut over all spanning trees, including either single-star competitor. This is a guarantee about the surrogate, not about SAC training success.

## Proposition 2. Local sensor faults and subsequent physical propagation

Fix a deterministic graph policy and the other inputs at one control step. Perturb private observation $o_k$ by $\delta$ while holding shared broadcasts fixed. If the graph distance from $k$ to $i$ exceeds $h$, the change in $a_i$ is exactly zero for every finite $\delta$. In particular the Jacobian block vanishes everywhere the derivative exists. Suppose that on the segment of the perturbation each reachable output has partial Lipschitz constant $L_{ik}$ for the Euclidean norm. Then
$$
\|\Delta a_{-k}\|_2 \le
\left(\sum_{i\ne k:\;{\rm dist}(k,i)\le h} L_{ik}^2\right)^{1/2}\|\delta\|_2 .
$$

**Proof.** Before message passing, the only changed local encoding is at $k$. If after round $r$ the changed embeddings lie in the closed radius-$r$ neighborhood, at round $r+1$ a changed message can reach only a neighbor of a changed sender. The recipient's old embedding can also keep its change. Induction and node-local heads prove the finite-perturbation claim. For each reachable output, the Lipschitz definition bounds its change by $L_{ik}\|\delta\|_2$. Squaring and summing gives the stated joint bound. For the networks here, compositions of linear maps, mean aggregation, clamps, ReLU and tanh are Lipschitz with frozen normalization. The operator norm of a block Jacobian is bounded by its Frobenius norm at the sampled point. A finite-change bound requires a supremum along the whole segment. A single sample estimates local sensitivity only.

**Closed-loop extension.** Couple healthy and faulty trajectories from the same state and any shared exogenous randomness. Suppose on the visited domain that dynamics obey $\|\Delta s^+\|\le L_s\|\Delta s\|+L_a\|\Delta a\|$, and that the clean policy composed with the observation function is $L_\pi$-Lipschitz in state. Bound the instantaneous sensor-induced command change over **all** nodes by Proposition 2 with $i=k$ included. Let $b$ bound this term plus any extra executed-action error from a locked actuator. At the faulty state, apply the perturbation bound first, then compare the two clean commands across states. For $e_t=\|\Delta s_t\|$ this gives
$$
\|\Delta a_t\|\le L_\pi e_t+b,\qquad
e_{t+1}\le (L_s+L_aL_\pi)e_t+L_a b.
$$
Writing $\lambda=L_s+L_aL_\pi$ and $e_0=0$, iteration gives $e_t\le L_a b\sum_{j=0}^{t-1}\lambda^j$. If $\gamma\lambda<1$ and $|\Delta r_t|\le r_s e_t+r_a\|\Delta a_t\|$, summing the geometric series yields
$$
|J_{\rm fault}-J_{\rm healthy}|\le
\frac{b}{1-\gamma}
\left[r_a+\frac{\gamma L_a(r_s+r_aL_\pi)}{1-\gamma\lambda}\right].
$$
This conditional extension explains how later contacts can propagate a fault across the entire hand even with No-Comm. A monolithic actor permits every direct Jacobian block, with magnitudes determined by its weights. Reachable sparse blocks may exceed dense blocks in norm. Native threshold success changes discontinuously at its decision boundary, and rigid contact transitions can change mode. The fault comparisons therefore measure native success directly. Direct sensor isolation alone gives no universal ranking of retention under either tactile or actuator faults.

## Remark 2.1. Unified Health–Fault Trade-off & Fault-Type Breakdown

The same block-Jacobian decomposition has two roles: missing off-diagonal blocks represent unavailable healthy coordination in Corollary 1.1; retained reachable blocks permit an observation perturbation to affect other nodes in Proposition 2. For a local isotropic perturbation in normalized tactile coordinates, its first-order off-source action variance is $\sigma_u^2\sum_{i\ne k}\|J^{\rm touch}_{ik}\|_F^2$. Native Gaussian noise is injected **before** frozen normalization, so $\sigma_u$ depends on each channel's training scale, and clipping further changes the perturbation. Private-input energy includes joints; tactile-only energy is the relevant submatrix for this fault.

This supplies a health–fault trade-off mechanism: a sparse policy can sacrifice healthy accuracy while limiting the growth of cross-node command error as noise grows. Phase 1 B4 at native $\sigma=2$ measured absolute success 68.0% for Monolithic-MLP, 71.9% for Full-Graph-GNN, 73.1% for Thumb-Star and 68.7% for Palm-Hub-Star. Adjacent-Chain (61.7%) and No-Comm (61.1%) did **not** beat the monolithic actor in absolute success, despite better retention. Thus H3 is supported for particular graphs, noise strengths and metrics, not for all sparse graphs. There is no Phase 1 $\sigma=4$ measurement; T2 extends the same paired protocol to it. Large $\|\delta\|$ requires a segment Lipschitz bound and direct evaluation, not extrapolation of a single healthy Jacobian. A teacher's $M$ diagnoses candidate links; each trained student's own Jacobian must be measured for its noise sensitivity.

Dropout instead injects $\delta=-\tau_k$: its size is state dependent and can be small when contacts are weak or absent, but it is not universally small. The dropout observation is structured, unlike unbounded Gaussian contamination. B4 measured 91.3% absolute dropout success for Monolithic-MLP versus 77.3% for Thumb-Star, with no corresponding sparse absolute-success advantage. This observation is consistent with modest effective corruption and the teacher's higher healthy performance; it does not prove that dropout must always preserve the ranking. An actuator lock changes the **executed action**, entering the closed-loop extension as $b_{\rm act}=\|a^{\rm executed}-a^{\rm commanded}\|$, without first passing through a sensor/message Jacobian. Structural sensor isolation cannot remove this term or replace lost actuation authority. B4 lock success was highest for Monolithic-MLP (72.8%, versus Thumb-Star 63.7%). These distinct fault mechanisms explain why a blanket fault-tolerance claim is unwarranted.

## Theory-Guided Closed-Loop Design

1. **Corollary 1.1 → five-edge `jacobian_mst`.** Freeze the three Phase 1 centralized teachers for each task. Evaluate all three on an identical bank consisting only of their archived healthy training episodes. Pool squared block norms over teachers and states, select one task-specific maximum spanning tree, and freeze it before student training. B5 outcomes are used only to report a descriptive correlation; they never enter edge scores or optimization. The resulting one-round, 16-dimensional graph sends exactly $2\times5\times16=160$ FP32 scalars per 40 ms step (4,000 scalars/s, 128,000 bits/s).
2. **Proposition 1 → annealed frozen-teacher Gaussian KL.** On each student's own healthy SAC+HER replay (including its relabeled goals), compute the same-seed teacher distribution using the teacher's frozen normalizer. For the teacher and student pre-tanh independent Gaussian heads, clip both log standard deviations to the native range $[-5,2]$ and use the exact expression
   $$D_{\rm KL}(\mu\|\nu)=\sum_{a=1}^{20}\left[\ell_{\nu,a}-\ell_{\mu,a}+\frac{e^{2\ell_{\mu,a}}+(m_{\mu,a}-m_{\nu,a})^2}{2e^{2\ell_{\nu,a}}}-\frac12\right].$$
   The training loss uses its **mean per action dimension**, i.e. the displayed joint KL divided by 20, averaged over the batch, with $\beta(t)=0.1\max(0,1-t/500000)$. No teacher gradients or normalizer updates are allowed. Tanh is bijective on the open support, so exact distribution KL is invariant under the shared squash (floating-point clipping is a numerical convention). Under the teacher occupancy, expected joint KL equals the numerator $C+\sum_i I(A_i;X\mid Z_i)+\eta(\nu)$ in Proposition 1; using student HER replay optimizes an empirical surrogate on a different distribution and does not certify the return bound. After 500,000 student interactions the weight is exactly zero; the remaining 500,000 interactions use pure SAC. Each distilled run discloses the reused 1M-step teacher plus 1M fresh student steps; the nondistilled student uses 1M steps, while teacher-based topology design is separately disclosed as an inherited design cost.
3. **Proposition 2 → nodewise message spectral constraint.** Independently constrain each sender's $64\times16$ message matrix to operator norm at most one, without mixing nodes. The implementation uses an exact batched SVD followed by $W_k\leftarrow W_k/\max(1,\sigma_{\max}(W_k))$ at initialization and after every actual optimizer update, outside CUDA Graph capture. This is projected constrained optimization; it does not differentiate through an SVD reparameterization. Exact SVD capture failed on this host, while the original projected-weight inference path remains capture compatible. All six projections are independent. For one mean-aggregation edge, a local bound factors as $L_{ik}\le L_{{\rm head},i}\,\deg(i)^{-1}\|W_{{\rm msg},k}\|_2 L_{{\rm enc},k}$ (with action squash nonexpansive). This constrains one multiplicative factor; it neither constrains the entire policy to be 1-Lipschitz nor guarantees better noise success. The option defaults off to preserve all Phase 1 state-dict keys and actions. No attention, routing, empty slots, fault labels or sensor-delay changes are introduced.

T2 tests these mechanisms sequentially at seed 42 on BlockRotateZ with the unchanged Phase 1 SAC+HER budget and official 25 Hz physics: MST; Thumb-Star+KL; MST+KL; MST+KL+spectral constraint. Both centralized upper bounds and the original Thumb-Star remain evaluation references. T2 must finish with all healthy/fault results, Jacobians, per-node compute and sample accounting before any T3 decision.

## Historical Phase 1 calibration on the BlockRotateZ replay

Every B3 final checkpoint contributed its last 16 full stochastic training episodes. The fixed deterministic actor was evaluated for derivatives on those states. Each trajectory archive and checkpoint is verified against the B3 manifest. All 51 runs, 816 episodes and 81,600 transitions are included. The per-run measurements, hashes and protocol are in [the calibration log](../results/logs/b4_theory.json).

**Contact probe.** For a node, predict the three components of the next 40 ms world-frame angular displacement from its own joint positions and velocities and any authorized pose and goal. The target is the shortest rotation vector corresponding to $q_{t+1}q_t^{-1}$, invariant to quaternion sign away from the angle-$\pi$ ambiguity. A second ridge model adds the node's native touch vector. Four folds split complete episodes by index modulo four. Scaling and intercepts use only the 12 training episodes per fold. The historical mean-squared-error penalty coefficient was fixed at 0.01 on standardized features. T1 additionally clips training and held-out standardized features to ±5, then recenters using only the clipped training-fold mean; the original unbounded held-out z-score remains logged. Report pooled held-out $R^2=1-\mathrm{SSE}/\mathrm{SST}$ across the three rotation coordinates and $\Delta R^2=R^2_{\rm touch}-R^2_{\rm base}$. The masked cells still record the physical sensors and support an offline diagnostic. Their trained actors do not see those coordinates.

**Direct sensitivity.** For each run, differentiate all 20 deterministic actions at control indices 0, 25, 50, 75 and 99 in all 16 episodes (4,080 states overall). Inputs use frozen training standard deviations before the actor's clipping step. A block comprises the source's private joint positions, velocities and touch, or just its touch. Only the named coordinates vary. Report the mean Frobenius norm, with action recipients on rows and input sources on columns. To measure the effect on all other nodes, stack the five off-source blocks, take the norm per sample, and then average. All graph-unreachable blocks and all tactile blocks in masked runs were exactly zero.

| Shared native-touch policy | Incremental held-out $R^2$ | Mean off-source Jacobian norm |
|---|---:|---:|
| Monolithic-MLP | +0.102 | 1.326 |
| Full-Graph-GNN | −0.165 | 0.863 |
| Palm-Hub-Star | −0.231 | 0.495 |
| Thumb-Star | +0.051 | 0.655 |
| Adjacent-Chain | −0.038 | 0.540 |
| No-Comm | +0.010 | 0.000 |

Table entries average equally over six source nodes and three training seeds. The contact probe measures incremental predictive accuracy on policy-specific replay. Its sign varies across cells. The masked Thumb-Star seed-43 ring finger gave $\Delta R^2=-838.216$, with a held-out tactile coordinate exceeding 15,000 training-fold standard deviations. Rare contacts and linear extrapolation can dominate these small validation folds. Differences in policy trajectories further limit cross-policy interpretation. The probe does not estimate the conditional mutual information in Proposition 1. On the task outcome itself, removing shared pose and goal access increased the full-graph advantage over No-Comm by 38.0 percentage points, while masking touch in Regime S changed it by −7.3 points. Both the positive and negative contrasts appear in the [three-seed B3 matrix](../results/b3_matrix.md).

Recompute the repaired T1 diagnostic from the repository root with all recorded B3 checkpoints and trajectory archives present; the table above remains the historical B4 result.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m dexcollab.utils.theory
~~~

## T1 measured calibration and limitations

The [T1 log](../results/logs/t1_jacobian_topology.json) uses 48 archived healthy stochastic training episodes per task, five fixed times per episode, and the same 240 raw states for each of its three frozen teachers: 720 Jacobian evaluations per task. This empirical state bank is not the discounted deterministic or stochastic teacher occupancy in Proposition 1. All source checkpoint and trajectory hashes are recorded. The primary coupling is the RMS block norm, so its square is the pooled empirical energy. B5 comparisons use the three shared/native seed outcomes, without fitting any coefficients to success. Full-Graph (zero cut) and No-Comm (maximal cut) anchor two ranks structurally, and the five graph outcomes are dependent; the logged asymptotic Spearman p-values are not independent confirmatory evidence. T1 uses zero new environment interactions and reuses 3M teacher training steps per task (6M total); the all-51-run probe is a separate inherited diagnostic.

| Topology | Block L_cut | Block L1 | Block B5 success | Egg L_cut | Egg L1 | Egg B5 success |
|---|---:|---:|---:|---:|---:|---:|
| full_graph | 0.000000 | 0.000000 | 77.67% | 0.000000 | 0.000000 | 90.67% |
| palm_star | 7.047716 | 11.659605 | 69.00% | 7.518049 | 11.887180 | 82.00% |
| thumb_star | 8.146837 | 12.088416 | 71.67% | 9.111135 | 12.292266 | 78.00% |
| adjacent_chain | 9.342414 | 13.086680 | 61.00% | 10.972027 | 13.763432 | 68.33% |
| no_comm | 13.610985 | 19.215884 | 60.67% | 15.859175 | 20.140050 | 44.67% |

Primary Spearman correlations (cut versus success) are **−0.9 for Block** and **−1.0 for Egg**, for both L2 and L1. The selected five-edge maximum spanning tree is the palm–wrist star for both tasks: `(0,5), (1,5), (2,5), (3,5), (4,5)` in the declared anatomical order. T2 Run 1 therefore repeats an existing Phase 1 graph selected by the declared criterion; it is not a novel edge structure. Its cuts are 7.047716 and 7.518049, respectively; equality with a single star is allowed by the tree-optimality theorem.

The requested two-task perfect ranking and Block thumb-star preference do **not** hold under this paired-state RMS-energy protocol. The log also reports an explicitly secondary historical convention: first average block norms on each teacher's own training states, then square. That reproduces perfect reverse ranking in both tasks, but Block's thumb/palm cuts are 5.310691/5.311814, a margin of only 0.001123 (about 0.02%). Using the shared bank with mean norms already changes Block's correlation to −0.9. The secondary Block tree is `(0,1), (0,4), (0,5), (2,5), (3,5)`; it does not select the primary T2 graph. This protocol sensitivity prevents claiming a robust theoretical explanation of Block's small empirical star ordering. No metric or state bank was selected to force perfect rank.

The chain spends links on FF–MF and MF–RF: their pooled energies are 0.479512/0.361956 on Block and 0.506986/0.341424 on Egg. MF–RF is Block's weakest pair; Egg's weakest pair is FF–RF (0.323184), while MF–RF remains among the weakest. Consequently the chain retains less teacher energy than either star. No-Comm cuts are larger for Egg (15.859175) than Block (13.610985), consistent with the larger B5 full-minus-no-communication gap (46 versus 17 percentage points). These results support a task-dependent coordination interpretation of H1/H2 but do not isolate physical contact as causal communication: object geometry and official goal definitions differ, and the masked-touch gap contrast did not replicate across the original holdout and B5.

The [repaired probe log](../results/logs/t1_contact_probe.json) covers all 51 Block policies, 816 episodes and 81,600 transitions. The former seed-43 masked Thumb-Star ring-finger outlier changes from ΔR²=−838.216 to **+0.035613**, while retaining its raw maximum held-out z-score **15,743.670415**. Across all 306 node/run cells the minimum repaired ΔR² is **−0.343710**. Clipping prevents unbounded feature extrapolation; negative held-out R² remains possible and is reported honestly.

Reproduce T1 with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/calibrate_theory_v2.py --overwrite`. Only explicitly named `t1_` files can be replaced; historical B logs stay intact.

## T2 seed-42 empirical closure

All four students completed 1,000,000 healthy native 25 Hz interactions and 123,800 SAC+HER updates. The only teacher was the user-confirmed completed seed-42 `b3_block_shared_touch_monolithic_mlp_s42_retry1.pt`; its interrupted 307,200-step predecessor was rejected. Each distilled run reports 1M reused teacher steps plus 1M student steps. No fault labels entered training. The [complete T2 report](../results/summary_t2.md) and [machine-readable paired evaluation](../results/logs/t2_seed42_gate.json) include both centralized references, the original thumb star and the original palm star, all fault strengths, all six-by-six coupling matrices and per-node budgets.

| Student | B5 healthy | B4 paired healthy | Noise σ=4 absolute / retention | Mean off-source private Jacobian |
|---|---:|---:|---:|---:|
| MST (palm star) | 70% | 75% | 56.2% / 74.93% | 0.533522 |
| Thumb-Star + KL | 76% | 87% | 76.6% / 88.05% | 0.671568 |
| MST + KL | 81% | 95% | 82.8% / 87.16% | 0.523294 |
| MST + KL + spectral projection | 80% | 90% | 75.2% / 83.56% | 0.481099 |

The result supports useful teacher guidance at this seed and budget, not an automatic benefit from every theoretical mechanism. The selected graph equals an existing palm star; the fresh pure-SAC run did not improve on its Phase 1 reference. Adding KL to that graph improved B5 healthy success by 11 points and σ=4 absolute success by 26.6 points, with an additional inherited teacher budget. The full spectral variant reduced the empirical off-source Jacobian by about 8.1% relative to MST+KL, while B5 healthy success fell by 1 point, B4 healthy by 5 points and σ=4 absolute success by 7.6 points. All six saved message matrices satisfy the spectral constraint (maximum measured operator norm 0.99999818). This is a concrete instance where controlling one Lipschitz factor and observing a lower healthy local sensitivity does not establish better closed-loop success.

The original seed-42 monolithic teacher achieved B5/B4 healthy 86%/91%, lock 73.25%, σ=4 noise 59.8% and dropout 94.4%. MST+KL reached lock 74.25% but dropout 92%; its lock retention (78.16%) remained below the monolithic 80.49%. Thus the earlier Phase 1 fault-type breakdown must not be promoted into a universal prohibition on absolute lock crossovers after a different training procedure. Healthy quality, fault type, perturbation size and optimization all matter. One training seed and 100 paired episodes per mode establish descriptive outcomes only; T3 remains unapproved.

The integrity check verifies all 72 old action fingerprints exactly, all 175 protected-file hashes, the official 0.002×20 physics, zero unreachable sampled Jacobians, checkpoint/teacher identities and exactly zero KL weight and loss in every recorded validation after 500k steps. New interactions total 6.30M: 4M student training, 0.86M internal validation/holdout and 1.44M frozen evaluation. Another 1.04M evaluation interactions are reused from unchanged archives. The 1M distillation teacher is reused across three students, and is a subset of the 3M inherited Block topology-design teachers (6M across both T1 tasks); these inherited costs must not be added as independent new interactions. Both preflight attempts used archived HER samples and zero new interactions; the overlapping-timing attempt is retained but excluded from the throughput comparison.

Reproduce or verify the authorized T2 cells with `uv run python scripts/run_theory_guided_training.py`, `uv run python scripts/evaluate_theory_guided.py --all --profile-device both`, and `uv run python scripts/verify_theory_guided.py`. Existing completed cells are hash-verified and reused; incomplete training evidence is never overwritten. On this session's mismatched-driver host prepend the process-only runtime environment recorded in `t1_runtime_environment.json`. There is no T3 launcher in this workflow.

## T3 three-seed empirical closure

The authorization statements above describe the historical T2 gate. The subsequent authorized T3 protocol fixes training seeds 42, 43 and 44, one million healthy student interactions, and the same-task/same-seed completed Phase 1 teacher. The coefficient is 0.1, linearly annealed to zero at 500k student interactions. Block includes the equal-distillation Full-Graph control; Egg compares the two five-edge stars. The accepted T2 Thumb+KL and MST+KL seed-42 students are reused without modification. Spectral projection remains only the separate T2 mechanism ablation. The [final report](../results/summary_final.md) provides the complete tables and accounting, with [B5 outcomes](../results/logs/t3_matrix.json) and [B4 outcomes and Jacobians](../results/logs/t3_fault_tolerance.json) as their sources.

**BlockRotateZ, measured trade-offs.** Entries are percentages, mean ± sample SD across three training seeds; B4 and B5 use their respective original paired reset schedules. Every fault mode has 100 episodes per checkpoint. Lock aggregates four non-thumb digits and noise aggregates five tactile digits.

| Policy | B5 healthy | B4 healthy | Lock | Noise σ=2 | Noise σ=4 |
|---|---:|---:|---:|---:|---:|
| Monolithic-MLP | 84.00 ± 3.46 | 90.33 ± 0.58 | 72.75 ± 0.66 | 68.00 ± 0.72 | 60.53 ± 1.81 |
| Full-Graph + KL | 82.00 ± 4.00 | 94.67 ± 1.15 | 72.17 ± 2.57 | 84.60 ± 0.92 | 79.53 ± 2.91 |
| Thumb-Star + KL | 77.00 ± 4.58 | 88.00 ± 1.00 | 70.33 ± 2.92 | 81.47 ± 1.85 | 77.47 ± 2.80 |
| MST / Palm-Star + KL | 82.33 ± 2.31 | 91.67 ± 2.89 | 71.17 ± 2.90 | 85.40 ± 1.80 | 82.33 ± 0.99 |

MST+KL exceeds Thumb+KL on B5 in each paired seed (differences +5, +3 and +8 pp; mean +5.33 ± 2.52 pp). This is consistent with the lower T1 palm cut under this common training procedure, while the original undistilled Block star ordering remains inverted. The cut therefore guides a constrained architecture choice; it does not dictate separately trained success.

The equal-KL Full-Graph control narrows the inference substantially. MST+KL minus Full-Graph+KL is +0.33 ± 2.31 pp on B5 and +2.80 ± 3.67 pp at σ=4, but −3.00 ± 3.61 pp on B4 healthy and −1.00 ± 0.43 pp on Lock. The σ=4 paired differences are +2.0, +6.8 and −0.4 pp, so the higher mean is not a win at every seed. With only three training seeds and no prespecified equivalence margin, similar observed B5 means do not establish equivalence. The valid resource statement is 160 rather than 480 message scalars per step with the measured health–fault trade-off. Both graph architectures allocate 14,042 parameters per node and 84,252 in total; the approximately 1/13 node-to-monolithic ratio uses the monolithic 184,104-parameter controller as a different reference, not the graph's total parameter count.

Relative to the original monolithic actor, MST+KL improves σ=2 by +17.40 ± 1.74 pp and σ=4 by +21.80 ± 1.31 pp, with positive paired differences in all three seeds. Its B5 healthy mean remains lower and its Lock difference is −1.58 ± 2.32 pp. This fault-type breakdown is consistent with Proposition 2: a local sensor perturbation can pass through messages, whereas a lock adds executed-action error directly. It does not prove a causal decomposition of the success gains. Distillation changes learned weights and occupancy as well as healthy competence.

On the same 240 healthy reference states, mean off-source private Jacobian norms are 1.317536 ± 0.054521 for Monolithic-MLP, 0.893708 ± 0.095325 for Full-Graph+KL, 0.718161 ± 0.047811 for Thumb+KL and 0.548042 ± 0.027694 for MST+KL. Unreachable one-round blocks are exactly zero. These sampled normalized-coordinate derivatives support the structural isolation mechanism; they are neither global finite-noise bounds nor a theorem ordering native success. The T2 spectral variant remains a direct counterexample to equating lower local sensitivity with improved performance, and T3 does not extend that variant.

**EggRotate, transfer and a failed ordering prediction.** Selected B5 comparisons are:

| Policy | B5 healthy, mean ± SD (%) | Seeds 42 / 43 / 44 (%) |
|---|---:|---:|
| Monolithic-MLP | 94.33 ± 0.58 | 94 / 94 / 95 |
| Palm-Star | 82.00 ± 1.00 | 83 / 82 / 81 |
| Thumb-Star | 78.00 ± 6.00 | 78 / 72 / 84 |
| MST / Palm-Star + KL | 93.67 ± 4.16 | 95 / 97 / 89 |
| Thumb-Star + KL | 95.00 ± 1.73 | 94 / 97 / 94 |

Relative to its original same-topology reference, MST+KL gains +11.67 ± 3.51 pp and Thumb+KL gains +17.00 ± 7.55 pp, with positive paired differences at every seed. However, MST minus Thumb under the common KL protocol is +1, 0 and −5 pp, giving −1.33 ± 3.21 pp. The expected stable cross-geometry MST advantage is **not supported**. The frozen palm cut 7.518049 remains lower than the thumb cut 9.111135; neither the graph nor the score was reselected using these test outcomes.

This separates the statements established by the theory from the observed optimization results. Corollary 1.1 proves optimality of the chosen tree for its fixed-teacher local surrogate, under its declared approximation assumptions. It does not prove a ranking after nonlinear, compressed, separately optimized SAC+HER policies change their weights and occupancy. Proposition 1 motivates a feasible teacher-KL training signal; the healthy HER replay objective is not its teacher-occupancy return certificate. Proposition 2 establishes exact direct isolation and a conditional perturbation bound, while actuator authority, physical feedback and threshold success still require measurement. T3 supports useful annealed teacher guidance and a measured sparse communication trade-off, not universal topology or fault dominance. With three training seeds, all comparisons remain descriptive.

The complete comparison contains 51 actors: 36 original Phase 1 references and 15 distilled students, including two unchanged T2 students. All 21 Block fault actors have 30 paired modes, and both CPU and GPU actor latency are measured after training ends. New T3 interactions total 18.425M: 13M student training, 2.795M internal evaluation and 2.630M frozen evaluation. Another 2M student training, 0.430M internal evaluation and 4.180M frozen evaluation interactions are reused. The six existing teachers account for 6M historical training steps, shared by graph design and KL and already contained in the 36M reference training budget. The 51 completed cohort actors therefore represent 51M distinct actor-training steps, not 57M. Disposable device preflight learners use archived samples and zero new environment interactions.

T3 retains the unchanged T2 seed-42 weights despite the host's NVIDIA runtime changing from the historical process-only 580.178.04 configuration to matching kernel/userspace 580.196.07. Source and protocol hashes are pinned; exact CPU action compatibility is checked separately and does not assert bitwise GPU-training reproducibility across driver versions. Reproduce the completed work with `scripts/t3_run_training.py`, `scripts/t3_evaluate.py`, `scripts/t3_render_results.py` and `scripts/t3_verify.py`; all archived B/T1/T2 evidence is preserved.

The [final integrity receipt](../results/logs/t3_validation.json) verifies all 72 original action fingerprints, 383 protected hashes, the 15 student identities and annealing logs, all 51 B5 actors, all 21×30 B4 cases, 422 ordered paired contrasts and 21 independently recomputed 240-state Jacobians. Full pytest passes 223 tests and Ruff passes. The audit performs no new environment transitions; scientific tables and figures remain derived from the frozen logged outcomes.
