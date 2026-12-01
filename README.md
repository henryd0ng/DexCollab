# DexCollab

**Role-Aware Finger-Level Policy Networks vs. Monolithic Policies for Concurrent Dexterous Manipulation**

Course project repository for **SI252 Reinforcement Learning: Networked Model Collaboration** (Fall 2026).

## Overview

`DexCollab` investigates **under what conditions a network of heterogeneous, compute-bounded small policies with communication cost constraints outperforms a single monolithic dexterous policy** across multiple performance measures (joint task success rate, OOD combinatorial generalization, sample efficiency, inference latency/FLOPs, and communication overhead).

Inspired by finger-level action ownership in concurrent multi-task manipulation (*DexCompose*), we formulate finger-subgroup collaboration as a **Factored Constrained MDP (CMDP)** solved via **Lagrangian PPO/SAC**, and validate our theoretical phase-transition conditions on:
1. **Layer 1 (`coupled_fingers`)**: A tunable multi-finger coupled physical simulation for sweeping coupling strength ($\epsilon$), combinatorial task complexity ($K_1 \times K_2$), and communication cost ($c_{\text{comm}}$).
2. **Layer 2 (`concurrent_hand`)**: A MuJoCo dexterous hand concurrent dual-task benchmark (simultaneous grasp stabilization + free-finger goal interaction).

See [PLAN.md](PLAN.md) for the full research plan, mathematical modeling, theory roadmap, and 6-week schedule.

## Quick Setup (`uv`)

```bash
cd /home/rimlab/SI252-RL/project/DexCollab
uv sync
```

To verify the installation:
```bash
uv run pytest
```

## Repository Layout

- `PLAN.md` — Master 6-week plan, math formulation, theory roadmap, and experiment matrix
- `configs/` — YAML configs for environments, baselines, and sweep grids
- `src/dexcollab/` — Core Python package (`envs/`, `models/`, `algos/`, `utils/`)
- `scripts/` — CLI entrypoints for training, phase-transition sweeps, and evaluation
- `docs/` — Proposal draft (`proposal.md`), proofs (`theory_notes.md`), report, and slides
- `results/` — Experiment logs and publication-ready figures
- `tests/` — Unit tests for environment physics, role masks, and communication accounting
