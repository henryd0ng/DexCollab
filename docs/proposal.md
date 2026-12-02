# SI252 Reinforcement Learning — Project Proposal Draft

> **Submission Deadline**: **2026-12-13 22:59**  
> **Required Fields**: Project Title + Full Names of All Team Members (1–3 students)

---

## Project Title
**DexCollab: Communication Topology, Implicit Contact Channels, and Fault Tolerance in Decentralized Multi-Finger Control**

## Team Members
- Member 1: `<Your Name / Student ID>` *(Role: Modeling, Theory, Decentralized MARL & Experiments)*
- Member 2: `<Teammate Name (e.g., why121368) / Student ID>` *(Role: ...)*
- *(Optional)* Member 3: `<Name / Student ID>`

---

## Brief Abstract (Optional Reference for Proposal / Report Intro)
A multi-fingered dexterous hand is naturally a physically distributed dynamical system composed of heterogeneous fingers coupled through object contact and local tactile sensing. Rather than splitting policies along arbitrary task labels or imposing artificial handicaps on monolithic baselines, we study decentralized collaboration from first principles on the industry-standard **24-DoF Shadow Dexterous Hand** in MuJoCo (`gymnasium-robotics`, 20 actuators, 92 native touch sensors, official 25 Hz control).

We decompose the hand into **6 anatomically heterogeneous agents**—Thumb (5 actuators), Index/FF (3), Middle/MF (3), Ring/RF (3), Little/LF (4), and Palm-Wrist Hub (2 wrist actuators + palm touch sensors)—connected via a communication graph $G = (V, E)$ with explicit bandwidth cost. Using Centralized Training with Decentralized Execution (**CTDE SAC + HER**), we compare `Monolithic-MLP` and a complete-graph `Full-Graph-GNN` upper bound against sparse topologies (`Thumb-Star`, `Palm-Hub-Star`, `Adjacent-Chain`, `No-Comm`) under two visibility regimes (Shared Object/Goal vs. Hub-Only Vision) and zero-shot single-finger fault injection. Together with an information-theoretic bound on implicit contact channels and a Lipschitz bound on fault propagation, we rigorously characterize the trade-offs across success rate, sample efficiency, communication bandwidth, per-node compute budget, and fault tolerance.
