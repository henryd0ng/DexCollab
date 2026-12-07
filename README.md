# DexCollab

**Communication Topology, Implicit Contact Channels, and Fault Tolerance in Decentralized Multi-Finger Control**

SI252 Reinforcement Learning, Fall 2026. Six policies control one official MuJoCo Shadow Dexterous Hand at 25 Hz. The experiments ask how much cross-finger communication helps when fingers can already sense the object through contact, and how a frozen controller responds to a failed finger. Start with the [theory-guided final report and LaTeX tables](results/summary_final.md), the [archived Phase 1 report](results/summary.md), the [report figures](results/figures/) or the [milestone record](PLAN.md).

## Three-seed theory-guided results

The following uses the same B5 reset seeds (420000000–420000099) for all 51 frozen comparison actors. Values are success percentages, mean ± sample SD over training seeds 42, 43 and 44. Each KL student uses 1M healthy student interactions and a reused same-task/same-seed 1M-step teacher, with coefficient 0.1 annealed to zero at 500k. [All measured tables and LaTeX](results/summary_final.md) · [B5 records](results/logs/t3_matrix.json)

| Policy | BlockRotateZ (%) | EggRotate (%) | FP32 message scalars/step |
|---|---:|---:|---:|
| Monolithic-MLP | 84.00 ± 3.46 | 94.33 ± 0.58 | 0 |
| Full-Graph-GNN | 77.67 ± 1.53 | 90.67 ± 2.52 | 480 |
| Palm-Hub-Star | 69.00 ± 4.36 | 82.00 ± 1.00 | 160 |
| Thumb-Star | 71.67 ± 5.03 | 78.00 ± 6.00 | 160 |
| Adjacent-Chain | 61.00 ± 2.65 | 68.33 ± 1.15 | 160 |
| No-Comm | 60.67 ± 8.14 | 44.67 ± 6.66 | 0 |
| Full-Graph + KL | 82.00 ± 4.00 | Not trained | 480 |
| Thumb-Star + KL | 77.00 ± 4.58 | 95.00 ± 1.73 | 160 |
| MST / Palm-Star + KL | 82.33 ± 2.31 | 93.67 ± 4.16 | 160 |

On Block, MST+KL exceeds Thumb+KL on B5 in all three seeds, with paired difference +5.33 ± 2.52 pp. Under zero-shot tactile noise σ=4 it reaches **82.33 ± 0.99%**, compared with Monolithic's 60.53 ± 1.81% and the fair Full-Graph+KL control's 79.53 ± 2.91%. MST+KL uses one third of Full-Graph's explicit communication. Each graph node allocates 14,042 parameters, compared with the monolithic controller's 184,104; the six-node total is 84,252. [Complete paired faults and Jacobians](results/logs/t3_fault_tolerance.json) · [Figure 7](results/figures/fig7_closed_loop_showdown.pdf)

The results establish a measured trade-off. Full-Graph+KL leads MST+KL on B4 healthy success (94.67% versus 91.67%) and Lock (72.17% versus 71.17%). Their B5 paired difference is only +0.33 ± 2.31 pp in favor of MST, with no prespecified equivalence claim. On Egg, both stars improve with KL, but MST minus Thumb+KL is **−1.33 ± 3.21 pp**; the expected stable cross-geometry MST advantage is not supported. The T1 cut remains a fixed-teacher local surrogate, and both selected trees equal the existing Palm-Star. [Figure 6](results/figures/fig6_theory_cut_alignment.pdf) · [Theory and limitations](docs/theory_notes.md)

T3 adds 13M student training, 2.795M internal evaluation and 2.630M frozen evaluation interactions: **18.425M new interactions**. Two accepted T2 students are reused unchanged. Six historical teachers are reused across KL variants and graph design; their 6M training steps are already included in the 36M original reference training. The 51 comparison actors represent 51M distinct completed actor-training steps. All old checkpoints and archived B/T1/T2 results are preserved. [Training and sample ledger](results/logs/t3_training_manifest.json)

## Archived Phase 1 results

The table shows the **training-run holdouts** for shared object pose and goal (Regime S), with native touch. Each cell is an independent task-specific training run for each of three seeds (42, 43, 44), with one million transitions per seed. Entries give mean success ± sample SD across seeds, in percentage points. Each checkpoint was scored on 100 deterministic episodes using the official final-step success flag. [BlockRotateZ matrix](results/b3_matrix.md) · [EggRotate matrix](results/b4_egg_matrix.md)

| Policy | BlockRotateZ (%) | EggRotate (%) | FP32 message scalars/step |
|---|---:|---:|---:|
| Monolithic-MLP | 89.0 ± 6.1 | 93.0 ± 2.6 | 0 |
| Full-Graph-GNN | 80.0 ± 1.0 | 88.7 ± 3.5 | 480 |
| Palm-Hub-Star | 73.0 ± 8.2 | 81.7 ± 4.2 | 160 |
| Thumb-Star | 75.0 ± 3.6 | 76.7 ± 2.3 | 160 |
| Adjacent-Chain | 62.7 ± 9.3 | 67.0 ± 2.6 | 160 |
| No-Comm | 59.7 ± 7.2 | 47.0 ± 2.6 | 0 |

B5 reloaded all 72 frozen checkpoints and applied the same 100 new reset seeds (420000000–420000099) to every policy. Across the three training seeds in Regime S with native touch, Monolithic-MLP and Full-Graph achieved 84.0% and 77.7% on BlockRotateZ and 94.3% and 90.7% on EggRotate. [Episode outcomes and weight hashes](results/logs/b5_reevaluation.json)

- **H1, topology.** On BlockRotateZ both stars beat the chain at the same bandwidth. Thumb-Star gave up 5.0 points and Palm-Hub-Star 7.0 points relative to Full-Graph at one third of its message traffic. Both stars also exceeded the chain on EggRotate, where Palm-Hub-Star ranked ahead of Thumb-Star. With three training seeds these are descriptive comparisons. Monolithic-MLP had the highest mean on both geometries. Its zero message count reflects centralized sensor access. [Learning curves and bandwidth frontier](results/figures/fig2_topology_pareto.pdf)
- **H2, implicit contact.** On BlockRotateZ the Full-Graph advantage over No-Comm grew from 20.3 to 58.3 points when only the palm–wrist hub could see the pose and goal (Regime H). Masking all 92 tactile readings in Regime S narrowed the gap to 13.0 points. Only the goal-access manipulation widened it. MuJoCo contact dynamics were identical in all three conditions. [Contact ablation and held-out tactile prediction](results/figures/fig3_implicit_contact_channel.pdf)
- **H3, faults.** Each of 18 frozen BlockRotateZ actors faced 25 conditions on the same 100 reset seeds. Under single-finger tactile noise at σ = 2, Monolithic-MLP, Thumb-Star and No-Comm achieved **68.0%, 73.1% and 61.1% absolute success** and retained **75.3%, 90.4% and 97.6%** of their own healthy performance. Ratios are formed per training seed before averaging over fingers and seeds. Monolithic-MLP led absolute success for locks (72.8%) and tactile dropout (91.3%). Fault type and the choice of metric affect which policy ranks first. [Fault measurements and direct gradient maps](results/figures/fig4_fault_tolerance.pdf)

## Hand, policies and compute

The sparse environments are `HandManipulateBlockRotateZ_ContinuousTouchSensors-v1` and `HandManipulateEggRotate_ContinuousTouchSensors-v1`. Every control step advances the official 0.002 s simulation by 20 substeps. In anatomical order the 24 joints, 20 actuators and 92 observed touch channels map as follows. [Measured XML names, indices and ownership](results/logs/b0_shadow_hand_spec.json)

| Node | Joints | Actuators | Touch |
|---|---:|---:|---:|
| Thumb | 5 | 5 | 15 |
| Index (FF) | 4 | 3 | 17 |
| Middle (MF) | 4 | 3 | 17 |
| Ring (RF) | 4 | 3 | 17 |
| Little (LF) | 5 | 4 | 18 |
| Palm–wrist hub | 2 | 2 | 8 |

SAC uses future-goal HER, per-coordinate normalization, centralized twin critics and 16 asynchronous environments. Graph actors have six independently parameterized encoders and local Gaussian action heads. One synchronous round sends 16 FP32 values on each active directed edge. A node can depend on another node's private inputs only within its communication radius. Autograd tests cover deterministic and stochastic action paths. [Policy and gradient tests](tests/test_graph_leakage.py) · [Proofs and replay calibration](docs/theory_notes.md)

The learnability run passed B2 at 716,800 training steps, with **260/300** independent successes (86.7%) after reloading seed 43. Its training program took 405.36 s on the RTX 5060 Ti, including internal evaluation. B3 and B4 then trained 51 Block and 18 Egg runs for **69 million training steps**, 123,800 gradient batches per run. Each run also used 215,000 transitions for validation and holdout. The successful runs accumulated 5.95 and 2.41 trainer-hours respectively, including internal evaluation and overlapping jobs. One interrupted Block run incurred additional work through its last logged 307,200 steps. [B2 verification](results/logs/b2_checkpoint_eval_s43.json) · [Block manifest](results/logs/b3_matrix.json) · [Egg manifest](results/logs/b4_egg_matrix.json)

B0 measured 1,114 single-environment and 6,300 asynchronous 16-environment transitions/s. On one normalized observation from the same Block seed-42 checkpoint, Monolithic-MLP took 0.0217 ms on one i5-14600K thread and 0.0499 ms on the RTX 5060 Ti. Full-Graph took 0.0398 and 0.1212 ms respectively (50 warmups, 1,000 timed forwards per device). These are actor latencies. The separate B2 optimizer benchmark measured 25.5 CPU and 1,668.6 CUDA-graph updates/s on the same resident batch of 256. [CPU/GPU actor profiles](results/b3_matrix.md) · [Optimizer benchmark](results/logs/b2_device_profile.json)

## Reproduce the results

Use Linux, `uv`, a CUDA-capable PyTorch installation and EGL for off-screen MuJoCo rendering. The recorded environment used Gymnasium 1.4.0, gymnasium-robotics 1.4.2 and MuJoCo 3.3.7. Run commands from the repository root. Git includes the source, configuration, logs, reports and rendered frames. Local weights, replay buffers and trajectory archives are ignored under `results/checkpoints/` (about 1.5 GiB on the experiment host). The manifests identify the original files by SHA-256.

**Rebuild the report and five figures from the recorded data.** These commands read the committed logs and hash-verified MuJoCo frame strip. The weights are optional for this path.

```bash
uv sync --frozen --extra dev
uv run python scripts/render_summary.py
uv run python scripts/plot_route_b.py
```

**Retrain and reevaluate in a separate worktree.** The following starts a fresh experiment while retaining the published results for comparison. Run this setup once from a checkout of the completed Route B revision.

```bash
git worktree add --detach ../DexCollab-reproduction HEAD
cd ../DexCollab-reproduction
mv results recorded-results
uv sync --frozen --extra dev
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
```

**B0–B1.** Inspect the live MuJoCo model, benchmark vectors, render an RGB frame and verify the anatomical mapping, fault wrapper and information boundary.

```bash
uv run python scripts/inspect_shadow_hand.py
uv run pytest -v tests/test_sanity.py tests/test_shadow_hand_marl.py tests/test_graph_leakage.py
```

**B2.** Reproduce the dense and sparse pilots and the independent seed-43 baseline. The sparse seed-42 pilot is extended from its saved replay and optimizer. The two validation targets reproduce the original stopping criteria. The independent 300-episode check enforces the 75% gate before the matrix. Numerical trajectories and wall times can vary with hardware and software.

```bash
uv run python scripts/profile_shadow.py
uv run python scripts/train_shadow.py --model monolithic --reward dense --seed 42 --steps 51200 --validation-target 0.75 --run-name b2_dense_s42
uv run python scripts/train_shadow.py --model monolithic --reward sparse --seed 42 --steps 51200 --validation-target 0.75 --run-name b2_sparse_s42
uv run python scripts/train_shadow.py --model monolithic --reward sparse --seed 42 --steps 1000000 --validation-target 0.75 --run-name b2_sparse_s42 --resume
uv run python scripts/verify_shadow_checkpoint.py results/checkpoints/b2_sparse_s42.pt --episodes 100 --first-seed 300000000 --output results/logs/b2_checkpoint_eval_s42.json
uv run python scripts/train_shadow.py --model monolithic --reward sparse --seed 43 --steps 1200000 --validation-target 0.86 --run-name b2_sparse_s43
uv run python scripts/verify_shadow_checkpoint.py results/checkpoints/b2_sparse_s43.pt --episodes 300 --first-seed 300001000 --output results/logs/b2_checkpoint_eval_s43.json
uv run python -c 'import json; from pathlib import Path; r = json.loads(Path("results/logs/b2_checkpoint_eval_s43.json").read_text()); assert r["episodes"] >= 50 and r["success_rate"] >= 0.75, r["success_rate"]'
```

**B3.** The training runner applies the fixed budget in the experiment configuration to all 17 Block conditions × three seeds. This covers six shared/native, five hub-only/native and six shared/masked policies. Training uses the native sparse reward, batch size 256, 0.125 gradient batches per training transition and 25 Hz for every architecture. The summary verifies hashes, reconciles logs and profiles the policies. [Experiment configuration](configs/exp_route_b.yaml) · [Anatomical configuration](configs/shadow_hand.yaml)

```bash
uv run python scripts/run_topology_matrix.py --task BlockRotateZ --device cuda
uv run python scripts/summarize_matrix.py --device cuda
```

The default runner trains one job at a time. On an interrupted reproduction, first confirm the trainer has exited, then repeat the same matrix command with `--retry-incomplete`. This keeps the partial logs and assigns a distinct name to the new attempt. Completed cells are verified and reused.

**B4.** Score frozen Block actors under zero commands to FF/MF/RF/LF and single-finger tactile faults. Train the six shared/native architectures independently on EggRotate. Calibrate the theory probes on Block replay, recapture the real MuJoCo frames and generate the 300 DPI PNG and PDF figures.

```bash
uv run python scripts/eval_fault_tolerance.py --episodes 100
uv run python scripts/run_topology_matrix.py --task EggRotate --device cuda
uv run python scripts/summarize_matrix.py --manifest results/logs/b4_egg_matrix.json --output results/logs/b4_egg_metrics.json --table results/b4_egg_matrix.md --device cuda
uv run python -m dexcollab.utils.theory
uv run python scripts/plot_route_b.py --capture
```

**B5.** Reevaluate all 72 final checkpoints (three B2, 51 B3, 18 B4). The default command verifies compatible scores already on disk, evaluates missing policies on the common episode seeds and regenerates the Markdown and LaTeX tables. A fresh workspace evaluates every policy.

```bash
uv run python scripts/evaluate_all.py
uv run pytest -v
uv run ruff check src scripts tests
```

To rerun every policy on the next disjoint block of paired reset seeds, use `uv run python scripts/evaluate_all.py --fresh`. It resumes an interrupted fresh pass and archives the previous evaluation in `results/logs/b5_reevaluation_runs/` before publishing the completed replacement.

The [Phase 1 report](results/summary.md) collects its checkpoint reevaluations and budget disclosures. The [engineering rules](AGENTS.md), [milestone record](PLAN.md) and [course proposal](docs/proposal.md) describe the experimental scope.

## Theory-guided closed-loop protocol

T1 selected a five-edge maximum spanning tree using RMS private-input Jacobian blocks of three frozen healthy teachers per task. Both selected trees equal the existing Palm-Star. Its missing-edge energy has descriptive Spearman correlation −0.9 with the five Phase 1 graph means on BlockRotateZ and −1.0 on EggRotate; it is a local approximation under stated covariance assumptions, not a guarantee of learned success. [Theory and assumptions](docs/theory_notes.md) · [Frozen calibration](results/logs/t1_jacobian_topology.json)

T3 compares Palm-Star/MST + KL and Thumb-Star + KL on both tasks and adds Full-Graph + KL on BlockRotateZ as the equal-distillation control. Every student receives one million healthy interactions, with KL coefficient 0.1 decreasing linearly to exactly zero at 500,000 interactions. The teacher is the completed Phase 1 Monolithic-MLP from the same task and training seed; the Block seed-42 teacher is the completed `retry1` checkpoint. KL uses the frozen teacher's own normalizer and is averaged over the batch and 20 pre-tanh Gaussian action coordinates. The remaining half of training is pure SAC+HER. No T3 student uses spectral projection. The four [T2 seed-42 mechanisms](results/summary_t2.md), including its spectral ablation, remain separate evidence.

Healthy evaluation uses B5 reset seeds 420000000–420000099. The Block fault panel uses B4 seeds 240000000–240000099, with 100 episodes for healthy, each of four non-thumb locks, each of five fingers at four tactile noise strengths, and each of five tactile dropouts. Retention is computed against the same training seed's B4 healthy rate before aggregation; every reported SD is the sample SD over three training seeds. Reused evaluations require identical checkpoint SHA-256 and episode protocol.

With the local archived checkpoints available, these commands verify completed cells, run only missing authorized work, and rebuild only T3 outputs. They never retrain the two reused T2 students or overwrite archived B/T1/T2 evidence:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
uv run python scripts/t3_run_training.py --jobs 2 --device cuda
uv run python scripts/t3_evaluate.py --all --profile-device both
uv run python scripts/t3_render_results.py
uv run python scripts/t3_verify.py
uv run pytest -v
uv run ruff check src scripts tests
```

The T3 scheduler pins source and configuration hashes and preserves incomplete runs for inspection. Its two concurrent trainers share the same fixed protocol; actor latency profiling runs after training ends. The current T3 NVIDIA kernel and userspace versions both equal 580.196.07, so the historical T1/T2 process-library workaround is not used. [Runtime record](results/logs/t3_runtime_environment.json) · [Training inventory](results/logs/t3_training_manifest.json)

Final T3 quality checks pass all 223 tests and Ruff. The [independent audit](results/logs/t3_validation.json) verifies all 72 Phase 1 action fingerprints, 383 protected file hashes, the complete paired outcome inventory and 21 recomputed 240-state Jacobians. The two figures have 300 DPI PNGs and single-page PDFs, with final artifact hashes bound to the [visual inspection receipt](results/logs/t3_visual_review.json).
