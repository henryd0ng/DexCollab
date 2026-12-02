# AGENTS.md — DexCollab (Route B) Engineering & Scientific Rules

This repository is the **SI252 Reinforcement Learning** course project **DexCollab**:
*Communication Topology, Implicit Contact Channels, and Fault Tolerance in Decentralized Multi-Finger Control*.

> Note: Earlier Layer-1 reduced-order toy experiments are archived on branch `codex/m0-m3` and are **superseded**. All active work follows **Route B** defined in `PLAN.md` (official 24-DoF Shadow Dexterous Hand in MuJoCo via `gymnasium-robotics`).

## Authoritative Plan
- Follow **`PLAN.md` Section 8 (Milestones B0 → B5)** strictly in order.
- Never skip a milestone's acceptance gate. After finishing a milestone, check off its boxes in `PLAN.md`, report real quantitative metrics, and create a clean `git commit`.

## Non-Negotiable Scientific & Engineering Guardrails

1. **NO SHORTCUTS / NO ARTIFICIAL HANDICAPS (Ironclad Rule)**:
   - **Never** artificially throttle, down-clock, or apply fake `step_skip` to the monolithic baseline. All methods run at the **exact same official Shadow Hand control frequency (25 Hz, `dt=0.002 × 20 substeps`)** and identical MuJoCo physics.
   - **Never** inject artificial sensor delays (e.g., 100 ms fake delay) just to force communication to look necessary.
   - **Never** invent custom toy XML hands or reduced-order 1D springs. Use ONLY the **industry-standard `gymnasium-robotics` 24-DoF Shadow Dexterous Hand** (20 actuators, 92 native touch sensors) with official environment physics and success criteria.
   - Report honest, scientific outcomes — including regimes where the centralized monolithic upper bound wins. Our goal is falsifiable scientific discovery (H1, H2, H3), not cherry-picking modular wins.

2. **Exact Anatomical Partition & Zero Information Leakage**:
   - The 20 actuators and 92 native touch sensors MUST be mapped programmatically from the live MuJoCo XML (`model.actuator`, `model.sensor`, `model.joint`) in Milestone B0 — never guess indices.
   - During decentralized execution, each of the 6 heterogeneous agents (Thumb, FF, MF, RF, LF, Palm-Wrist Hub) may ONLY read its assigned local observations plus messages sent across active edges of the communication graph $G=(V,E)$.
   - Enforce strict zero information leakage with PyTorch gradient tests: perturbing agent $j$'s private input MUST produce identically zero gradient on agent $i$'s action whenever $(j, i)$ is unreachable within the graph's message-passing hops.

3. **Architectural Control (`Full-Graph-GNN`)**:
   - Always include BOTH **`Monolithic-MLP`** AND **`Full-Graph-GNN`** (complete graph $K_6$, unconstrained message passing) as centralized upper bounds so graph inductive bias is cleanly separated from communication restriction.

4. **Learnability Gate Before Sweeping (B2 Gate)**:
   - Do NOT launch multi-topology sweeps until the single-agent centralized learner (`Monolithic-MLP` with SAC+HER / TD3+HER) is proven to achieve **strong, reliable success ($\ge 75\%$)** on the primary task (`HandManipulateBlockRotateZ`) at official 25 Hz on this RTX 5060 Ti host.

5. **Environment Isolation (`uv`) & Hardware Discipline**:
   - Always run commands via `uv run ...` (e.g., `uv run pytest -v`, `uv run python scripts/...`). Never modify system Python.
   - Benchmark GPU vs. CPU throughput and keep all latency / FLOPs comparisons on the exact same device.

6. **Scientific Integrity (No Fake Data)**:
   - Never hardcode, mock, or fabricate metrics, learning curves, or plot values. Every figure in `results/figures/` and table in `results/summary.md` must come from real logged runs in `results/logs/`.
   - Disclose all budgets transparently: total environment interactions, per-agent and total actor parameters, dense FLOPs, communication bandwidth (active directed edges × message dim × rate), and seeds.

7. **Verification Before Stopping**:
   - Before ending any milestone, run `uv run pytest -v` and `uv run ruff check src scripts tests`, verify all gate metrics, update checkboxes in `PLAN.md`, and make a clean `git commit`.
