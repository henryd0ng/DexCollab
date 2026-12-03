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

## Calibration on the BlockRotateZ replay

Every B3 final checkpoint contributed its last 16 full stochastic training episodes. The fixed deterministic actor was evaluated for derivatives on those states. Each trajectory archive and checkpoint is verified against the B3 manifest. All 51 runs, 816 episodes and 81,600 transitions are included. The per-run measurements, hashes and protocol are in [the calibration log](../results/logs/b4_theory.json).

**Contact probe.** For a node, predict the three components of the next 40 ms world-frame angular displacement from its own joint positions and velocities and any authorized pose and goal. The target is the shortest rotation vector corresponding to $q_{t+1}q_t^{-1}$, invariant to quaternion sign away from the angle-$\pi$ ambiguity. A second ridge model adds the node's native touch vector. Four folds split complete episodes by index modulo four. Scaling and intercepts use only the 12 training episodes per fold. The mean-squared-error penalty coefficient is fixed at 0.01 on standardized features. Report pooled held-out $R^2=1-\mathrm{SSE}/\mathrm{SST}$ across the three rotation coordinates and $\Delta R^2=R^2_{\rm touch}-R^2_{\rm base}$. The masked cells still record the physical sensors and support an offline diagnostic. Their trained actors do not see those coordinates.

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

Reproduce the calibration from the repository root with all recorded B3 checkpoints and trajectory archives present.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m dexcollab.utils.theory
~~~
