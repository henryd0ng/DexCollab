# DexCollab

**Communication Topology, Implicit Contact Channels, and Fault Tolerance in Decentralized Multi-Finger Control**

Course project repository for **SI252 Reinforcement Learning: Networked Model Collaboration** (Fall 2026).

## Overview

`DexCollab` investigates **networked collaboration among physically heterogeneous small policies** on the industry-standard **24-DoF Shadow Dexterous Hand** (`gymnasium-robotics` / MuJoCo, 20 actuators, 92 native touch sensors, official 25 Hz control).

Following first principles of the hand's kinematic tree and contact mechanics, we decompose control into **6 anatomically heterogeneous agents**:
- **Thumb** (5 actuators)
- **First Finger / FF** (3 actuators)
- **Middle Finger / MF** (3 actuators)
- **Ring Finger / RF** (3 actuators)
- **Little Finger / LF** (4 actuators)
- **Palm-Wrist Hub** (2 wrist actuators + palm touch sensors)

Without artificial shortcuts (no monolithic down-clocking, no fake sensor delays, no synthetic toy hands), we evaluate 6 architectures (`Monolithic-MLP`, `Full-Graph-GNN`, `Palm-Hub-Star`, `Thumb-Star`, `Adjacent-Chain`, `No-Comm`) under **CTDE SAC + HER** to test three falsifiable scientific hypotheses:
- **H1 (Topological Efficiency)**: 5-edge star topologies (`Thumb-Star` / `Palm-Hub-Star`) approach 15-edge `Full-Graph-GNN` at 1/3 bandwidth and beat 5-edge `Adjacent-Chain`.
- **H2 (Contact as an Implicit Channel)**: Physical object contact and local touch sensors carry substantial cross-finger information (quantified by comparing Shared-Goal vs. Hub-Only-Vision and tactile ablation).
- **H3 (Fault Tolerance)**: Under zero-shot finger actuator lock or tactile sensor dropout/noise, sparse decentralized topologies degrade more gracefully than `Monolithic-MLP`.

See [PLAN.md](PLAN.md) for the complete mathematical formulation, theoretical proof roadmap, and Milestone B0–B5 execution checklist, and [AGENTS.md](AGENTS.md) for engineering guardrails.

*(Historical note: initial reduced-order Layer-1 toy experiments are archived on branch `codex/m0-m3`.)*

## Quick Setup (`uv`)

```bash
cd /home/rimlab/SI252-RL/project/DexCollab
uv sync --extra dev
uv run pytest -v
uv run ruff check src scripts tests
```

## Key Documents

- [PLAN.md](PLAN.md) — Master Route B research plan, math modeling, hypotheses, and B0–B5 execution checklist
- [AGENTS.md](AGENTS.md) — Non-negotiable engineering & scientific guardrails
- [docs/proposal.md](docs/proposal.md) — SI252 Proposal draft (due 2026-12-13 22:59)
- [docs/theory_notes.md](docs/theory_notes.md) — Formal proofs for Propositions 1 & 2
