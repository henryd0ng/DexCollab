# SI252 Reinforcement Learning — Project Proposal Draft

> **Submission Deadline**: **2026-12-13 22:59**  
> **Required Fields**: Project Title + Full Names of All Team Members (1–3 students)

---

## Project Title
**DexCollab: Role-Aware Finger-Level Policy Networks vs. Monolithic Policies for Concurrent Dexterous Manipulation**

## Team Members
- Member 1: `<Your Name / Student ID>` *(Role: Mathematical Modeling, Theory, Simulation)*
- *(Optional)* Member 2: `<Name / Student ID>`
- *(Optional)* Member 3: `<Name / Student ID>`

---

## Brief Abstract (Optional Reference for Proposal / Report Intro)
Multi-fingered dexterous hands frequently need to perform concurrent tasks—such as maintaining a stable grasp on an object while using remaining fingers to press a button or manipulate a secondary target. While a monolithic Behavior Foundation Model (BFM) captures full-hand physical coupling, it suffers from combinatorial generalization bottlenecks across task pairs, multi-task gradient interference, and high per-step inference latency. Conversely, decomposing control into heterogeneous, compute-bounded finger-level specialist policies reduces combinatorial complexity but incurs performance degradation when inter-finger mechanical coupling requires cross-policy coordination under communication cost constraints.

In this project, we formalize role-aware finger-level collaboration as a **Factored Constrained Markov Decision Process (CMDP)** with dynamic action ownership masks and event-triggered inter-policy communication. We theoretically characterize the phase-transition conditions—spanning physical coupling strength ($\epsilon$), task combinatorial diversity ($K_1 \times K_2$), inference latency, and communication cost ($c_{\text{comm}}$)—under which a collaborative small-policy network strictly outperforms a single large dexterous policy across success rate, OOD generalization, sample efficiency, and compute latency. Finally, we validate our theory via both a controllable coupled multi-finger simulator and a MuJoCo dexterous hand concurrent manipulation benchmark.
