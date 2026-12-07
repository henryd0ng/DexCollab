# DexCollab - final Route B theory-guided results

The fair Block comparison shows a bandwidth/fault-tolerance trade-off: MST/Palm-Star + KL reaches 82.33 ± 2.31% B5 healthy success versus 82.00 ± 4.00% for Full-Graph + KL. At B4 noise σ=4 their absolute success rates are 82.33 ± 0.99% and 79.53 ± 2.91%, respectively, with 160 versus 480 message scalars per step. Full tables below retain the health/Lock counterexamples and paired variability.

On Egg, MST/Palm-Star + KL reaches 93.67 ± 4.16% while Thumb-Star + KL reaches 95.00 ± 1.73%; the matched-seed difference is -1.33 ± 3.21 pp. The hypothesized stable cross-geometry superiority of the lower-cut MST is not supported. KL improves both original star policies, but the frozen teacher cut does not guarantee the ranking of policies learned after distillation.

All policies use the official 24-DoF Shadow Hand at 25 Hz, shared object/goal observations and native touch. Three training seeds (42, 43, 44) are the units of replication. Every uncertainty below is the sample standard deviation (ddof=1), not a confidence interval and not episode-level variability.

T3 adds the same-teacher, same-budget Full-Graph + KL control on BlockRotateZ. Every KL student uses coefficient 0.1, linear annealing to zero at 500k student steps, and a full 1M student steps. The teacher is the matching task and training seed's completed Phase 1 Monolithic-MLP. No fault labels, artificial delays or control-rate changes enter training. Spectral normalization remains a separate T2 seed-42 ablation and is not expanded in T3.

B5 healthy reset seeds are 420000000-420000099. B4 healthy and each fault use 240000000-240000099. Success is the final-step official is_success at step 100. Locks average four non-thumb digits; noise/dropout average five digits. Retention is computed within each training seed against its own paired B4 healthy score, then averaged over training seeds.

## Runtime provenance and compatibility scope

T3 ran on NVIDIA GeForce RTX 5060 Ti with NVIDIA kernel/userspace 580.196.07, PyTorch 2.15.0+cu132 and CUDA 13.2. The kernel and installed user libraries match; T3 uses no process-scoped driver-library override. See [T3 runtime record](logs/t3_runtime_environment.json). The historical T2 seed-42 runs used NVIDIA 580.178.04 with the process-only library override documented in the archived [T1/T2 runtime record](logs/t1_runtime_environment.json). The two accepted T2 students (Palm/MST + KL and Thumb-Star + KL) are retained unchanged as requested, alongside thirteen new T3 students. Training source code and protocol are frozen, but the GPU driver versions across these stages are not identical. No equivalence of their GPU training trajectories is assumed.

The 72-checkpoint Phase 1 CPU FP32 action-fingerprint check addresses backward-compatible loading and outputs under its fixed inference settings. It is separate from GPU training determinism and cannot establish that different driver versions produce identical learned policies. All reported T3 latency comparisons are measured afresh on the same current host and device.

The [CPU/GPU preflight](logs/t3_preflight.json) used 288 warmup/timed gradient batches across disposable learners and an archived healthy HER batch. It generated zero new environment interactions and its learners were discarded; its updates are not included among student-training updates. The interaction ledger therefore adds no preflight samples.

## Frozen T1 theory calibration

BlockRotateZ: descriptive Spearman correlation across the five graph topologies is -0.90. The teacher-only maximum spanning tree is Palm-Star: Thumb–Palm, FF–Palm, MF–Palm, RF–Palm and LF–Palm. These five undirected edges cost 160 FP32 scalars per step under one message-passing round.

EggRotate: descriptive Spearman correlation across the five graph topologies is -1.00. The teacher-only maximum spanning tree is Palm-Star: Thumb–Palm, FF–Palm, MF–Palm, RF–Palm and LF–Palm. These five undirected edges cost 160 FP32 scalars per step under one message-passing round.

| Task | Topology | Squared cut energy | L1 cut | B5 success ± SD (%) |
| --- | ---: | ---: | ---: | ---: |
| BlockRotateZ | Full-Graph-GNN | 0.000000 | 0.000000 | 77.67 ± 1.53 |
| BlockRotateZ | Palm-Star | 7.047716 | 11.659605 | 69.00 ± 4.36 |
| BlockRotateZ | Thumb-Star | 8.146837 | 12.088416 | 71.67 ± 5.03 |
| BlockRotateZ | Adjacent-Chain | 9.342414 | 13.086680 | 61.00 ± 2.65 |
| BlockRotateZ | No-Comm | 13.610985 | 19.215884 | 60.67 ± 8.14 |
| EggRotate | Full-Graph-GNN | 0.000000 | 0.000000 | 90.67 ± 2.52 |
| EggRotate | Palm-Star | 7.518049 | 11.887180 | 82.00 ± 1.00 |
| EggRotate | Thumb-Star | 9.111135 | 12.292266 | 78.00 ± 6.00 |
| EggRotate | Adjacent-Chain | 10.972027 | 13.763432 | 68.33 ± 1.15 |
| EggRotate | No-Comm | 15.859175 | 20.140050 | 44.67 ± 6.66 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Frozen T1 RMS missing-edge cut energy and paired Phase 1 B5 success}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\hline
Task & Topology & Squared cut energy & L1 cut & B5 success $\pm$ SD (\%) \\
\hline
BlockRotateZ & Full-Graph-GNN & 0.000000 & 0.000000 & 77.67 $\pm$ 1.53 \\
BlockRotateZ & Palm-Star & 7.047716 & 11.659605 & 69.00 $\pm$ 4.36 \\
BlockRotateZ & Thumb-Star & 8.146837 & 12.088416 & 71.67 $\pm$ 5.03 \\
BlockRotateZ & Adjacent-Chain & 9.342414 & 13.086680 & 61.00 $\pm$ 2.65 \\
BlockRotateZ & No-Comm & 13.610985 & 19.215884 & 60.67 $\pm$ 8.14 \\
EggRotate & Full-Graph-GNN & 0.000000 & 0.000000 & 90.67 $\pm$ 2.52 \\
EggRotate & Palm-Star & 7.518049 & 11.887180 & 82.00 $\pm$ 1.00 \\
EggRotate & Thumb-Star & 9.111135 & 12.292266 & 78.00 $\pm$ 6.00 \\
EggRotate & Adjacent-Chain & 10.972027 & 13.763432 & 68.33 $\pm$ 1.15 \\
EggRotate & No-Comm & 15.859175 & 20.140050 & 44.67 $\pm$ 6.66 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

The primary cut is the sum of squared missing directed entries of the strictly paired RMS coupling matrix. It is not the square root of that sum. The Block Palm/Thumb rank inversion in the undistilled baselines is retained honestly: the primary correlation is not a perfect ordering in both tasks.

## Three-seed healthy performance

| Task | Policy | Mean ± SD (%) | Seeds 42 / 43 / 44 (%) |
| --- | ---: | ---: | ---: |
| BlockRotateZ | Monolithic-MLP | 84.00 ± 3.46 | 86 / 86 / 80 |
| BlockRotateZ | Full-Graph-GNN | 77.67 ± 1.53 | 76 / 78 / 79 |
| BlockRotateZ | Palm-Star | 69.00 ± 4.36 | 72 / 71 / 64 |
| BlockRotateZ | Thumb-Star | 71.67 ± 5.03 | 71 / 77 / 67 |
| BlockRotateZ | Adjacent-Chain | 61.00 ± 2.65 | 59 / 60 / 64 |
| BlockRotateZ | No-Comm | 60.67 ± 8.14 | 57 / 70 / 55 |
| BlockRotateZ | Full-Graph + KL | 82.00 ± 4.00 | 78 / 86 / 82 |
| BlockRotateZ | Thumb-Star + KL | 77.00 ± 4.58 | 76 / 82 / 73 |
| BlockRotateZ | MST / Palm-Star + KL | 82.33 ± 2.31 | 81 / 85 / 81 |
| EggRotate | Monolithic-MLP | 94.33 ± 0.58 | 94 / 94 / 95 |
| EggRotate | Full-Graph-GNN | 90.67 ± 2.52 | 91 / 88 / 93 |
| EggRotate | Palm-Star | 82.00 ± 1.00 | 83 / 82 / 81 |
| EggRotate | Thumb-Star | 78.00 ± 6.00 | 78 / 72 / 84 |
| EggRotate | Adjacent-Chain | 68.33 ± 1.15 | 67 / 69 / 69 |
| EggRotate | No-Comm | 44.67 ± 6.66 | 37 / 49 / 48 |
| EggRotate | Thumb-Star + KL | 95.00 ± 1.73 | 94 / 97 / 94 |
| EggRotate | MST / Palm-Star + KL | 93.67 ± 4.16 | 95 / 97 / 89 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B5 healthy success across three training seeds}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrr}
\hline
Task & Policy & Mean $\pm$ SD (\%) & Seeds 42 / 43 / 44 (\%) \\
\hline
BlockRotateZ & Monolithic-MLP & 84.00 $\pm$ 3.46 & 86 / 86 / 80 \\
BlockRotateZ & Full-Graph-GNN & 77.67 $\pm$ 1.53 & 76 / 78 / 79 \\
BlockRotateZ & Palm-Star & 69.00 $\pm$ 4.36 & 72 / 71 / 64 \\
BlockRotateZ & Thumb-Star & 71.67 $\pm$ 5.03 & 71 / 77 / 67 \\
BlockRotateZ & Adjacent-Chain & 61.00 $\pm$ 2.65 & 59 / 60 / 64 \\
BlockRotateZ & No-Comm & 60.67 $\pm$ 8.14 & 57 / 70 / 55 \\
BlockRotateZ & Full-Graph + KL & 82.00 $\pm$ 4.00 & 78 / 86 / 82 \\
BlockRotateZ & Thumb-Star + KL & 77.00 $\pm$ 4.58 & 76 / 82 / 73 \\
BlockRotateZ & MST / Palm-Star + KL & 82.33 $\pm$ 2.31 & 81 / 85 / 81 \\
EggRotate & Monolithic-MLP & 94.33 $\pm$ 0.58 & 94 / 94 / 95 \\
EggRotate & Full-Graph-GNN & 90.67 $\pm$ 2.52 & 91 / 88 / 93 \\
EggRotate & Palm-Star & 82.00 $\pm$ 1.00 & 83 / 82 / 81 \\
EggRotate & Thumb-Star & 78.00 $\pm$ 6.00 & 78 / 72 / 84 \\
EggRotate & Adjacent-Chain & 68.33 $\pm$ 1.15 & 67 / 69 / 69 \\
EggRotate & No-Comm & 44.67 $\pm$ 6.66 & 37 / 49 / 48 \\
EggRotate & Thumb-Star + KL & 95.00 $\pm$ 1.73 & 94 / 97 / 94 \\
EggRotate & MST / Palm-Star + KL & 93.67 $\pm$ 4.16 & 95 / 97 / 89 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Matched-seed healthy differences

Differences are formed within each training seed before computing mean ± SD. Positive values favor the first policy. No equivalence margin or significance claim is inferred from only three training seeds.

| Task | Policy | Reference | Paired Δ ± SD (pp) | Seeds 42 / 43 / 44 (pp) |
| --- | ---: | ---: | ---: | ---: |
| BlockRotateZ | MST / Palm-Star + KL | Palm-Star | 13.33 ± 4.04 | +9 / +14 / +17 |
| BlockRotateZ | Thumb-Star + KL | Thumb-Star | 5.33 ± 0.58 | +5 / +5 / +6 |
| BlockRotateZ | MST / Palm-Star + KL | Thumb-Star + KL | 5.33 ± 2.52 | +5 / +3 / +8 |
| BlockRotateZ | MST / Palm-Star + KL | Monolithic-MLP | -1.67 ± 3.06 | -5 / -1 / +1 |
| BlockRotateZ | MST / Palm-Star + KL | Full-Graph-GNN | 4.67 ± 2.52 | +5 / +7 / +2 |
| BlockRotateZ | Thumb-Star + KL | Monolithic-MLP | -7.00 ± 3.00 | -10 / -4 / -7 |
| BlockRotateZ | Full-Graph + KL | Full-Graph-GNN | 4.33 ± 3.21 | +2 / +8 / +3 |
| BlockRotateZ | MST / Palm-Star + KL | Full-Graph + KL | 0.33 ± 2.31 | +3 / -1 / -1 |
| BlockRotateZ | Thumb-Star + KL | Full-Graph + KL | -5.00 ± 3.61 | -2 / -4 / -9 |
| EggRotate | MST / Palm-Star + KL | Palm-Star | 11.67 ± 3.51 | +12 / +15 / +8 |
| EggRotate | Thumb-Star + KL | Thumb-Star | 17.00 ± 7.55 | +16 / +25 / +10 |
| EggRotate | MST / Palm-Star + KL | Thumb-Star + KL | -1.33 ± 3.21 | +1 / +0 / -5 |
| EggRotate | MST / Palm-Star + KL | Monolithic-MLP | -0.67 ± 4.73 | +1 / +3 / -6 |
| EggRotate | MST / Palm-Star + KL | Full-Graph-GNN | 3.00 ± 6.56 | +4 / +9 / -4 |
| EggRotate | Thumb-Star + KL | Monolithic-MLP | 0.67 ± 2.08 | +0 / +3 / -1 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B5 paired success differences}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\hline
Task & Policy & Reference & Paired $\Delta$ $\pm$ SD (pp) & Seeds 42 / 43 / 44 (pp) \\
\hline
BlockRotateZ & MST / Palm-Star + KL & Palm-Star & 13.33 $\pm$ 4.04 & +9 / +14 / +17 \\
BlockRotateZ & Thumb-Star + KL & Thumb-Star & 5.33 $\pm$ 0.58 & +5 / +5 / +6 \\
BlockRotateZ & MST / Palm-Star + KL & Thumb-Star + KL & 5.33 $\pm$ 2.52 & +5 / +3 / +8 \\
BlockRotateZ & MST / Palm-Star + KL & Monolithic-MLP & -1.67 $\pm$ 3.06 & -5 / -1 / +1 \\
BlockRotateZ & MST / Palm-Star + KL & Full-Graph-GNN & 4.67 $\pm$ 2.52 & +5 / +7 / +2 \\
BlockRotateZ & Thumb-Star + KL & Monolithic-MLP & -7.00 $\pm$ 3.00 & -10 / -4 / -7 \\
BlockRotateZ & Full-Graph + KL & Full-Graph-GNN & 4.33 $\pm$ 3.21 & +2 / +8 / +3 \\
BlockRotateZ & MST / Palm-Star + KL & Full-Graph + KL & 0.33 $\pm$ 2.31 & +3 / -1 / -1 \\
BlockRotateZ & Thumb-Star + KL & Full-Graph + KL & -5.00 $\pm$ 3.61 & -2 / -4 / -9 \\
EggRotate & MST / Palm-Star + KL & Palm-Star & 11.67 $\pm$ 3.51 & +12 / +15 / +8 \\
EggRotate & Thumb-Star + KL & Thumb-Star & 17.00 $\pm$ 7.55 & +16 / +25 / +10 \\
EggRotate & MST / Palm-Star + KL & Thumb-Star + KL & -1.33 $\pm$ 3.21 & +1 / +0 / -5 \\
EggRotate & MST / Palm-Star + KL & Monolithic-MLP & -0.67 $\pm$ 4.73 & +1 / +3 / -6 \\
EggRotate & MST / Palm-Star + KL & Full-Graph-GNN & 3.00 $\pm$ 6.56 & +4 / +9 / -4 \\
EggRotate & Thumb-Star + KL & Monolithic-MLP & 0.67 $\pm$ 2.08 & +0 / +3 / -1 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## BlockRotateZ zero-shot faults

Each mode contains 100 paired episodes per checkpoint. A retention above 100% is possible on finite episodes. Both absolute success and retention are reported; these are different outcomes.

### Absolute success (%)

| Policy | Healthy B4 | Lock | Noise 0.5 | Noise 1 | Noise 2 | Noise 4 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | 90.33 ± 0.58 | 72.75 ± 0.66 | 78.87 ± 1.33 | 74.40 ± 2.75 | 68.00 ± 0.72 | 60.53 ± 1.81 | 91.27 ± 2.93 |
| Full-Graph-GNN | 88.67 ± 4.16 | 63.83 ± 4.25 | 79.20 ± 4.66 | 77.60 ± 3.54 | 71.87 ± 4.84 | 68.73 ± 5.37 | 82.20 ± 4.58 |
| Palm-Star | 76.33 ± 12.42 | 60.08 ± 5.13 | 72.07 ± 5.02 | 70.13 ± 6.07 | 68.73 ± 5.66 | 64.80 ± 4.65 | 73.87 ± 9.50 |
| Thumb-Star | 81.00 ± 4.58 | 63.75 ± 3.77 | 76.80 ± 5.38 | 76.67 ± 3.93 | 73.13 ± 3.60 | 72.47 ± 0.99 | 77.33 ± 3.93 |
| Full-Graph + KL | 94.67 ± 1.15 | 72.17 ± 2.57 | 88.20 ± 1.06 | 86.13 ± 1.47 | 84.60 ± 0.92 | 79.53 ± 2.91 | 90.27 ± 1.70 |
| Thumb-Star + KL | 88.00 ± 1.00 | 70.33 ± 2.92 | 84.33 ± 2.58 | 83.60 ± 1.78 | 81.47 ± 1.85 | 77.47 ± 2.80 | 85.13 ± 2.30 |
| MST / Palm-Star + KL | 91.67 ± 2.89 | 71.17 ± 2.90 | 91.00 ± 2.51 | 88.40 ± 0.92 | 85.40 ± 1.80 | 82.33 ± 0.99 | 91.33 ± 0.83 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B4 Absolute success (\%) across three training seeds}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\hline
Policy & Healthy B4 & Lock & Noise 0.5 & Noise 1 & Noise 2 & Noise 4 & Dropout \\
\hline
Monolithic-MLP & 90.33 $\pm$ 0.58 & 72.75 $\pm$ 0.66 & 78.87 $\pm$ 1.33 & 74.40 $\pm$ 2.75 & 68.00 $\pm$ 0.72 & 60.53 $\pm$ 1.81 & 91.27 $\pm$ 2.93 \\
Full-Graph-GNN & 88.67 $\pm$ 4.16 & 63.83 $\pm$ 4.25 & 79.20 $\pm$ 4.66 & 77.60 $\pm$ 3.54 & 71.87 $\pm$ 4.84 & 68.73 $\pm$ 5.37 & 82.20 $\pm$ 4.58 \\
Palm-Star & 76.33 $\pm$ 12.42 & 60.08 $\pm$ 5.13 & 72.07 $\pm$ 5.02 & 70.13 $\pm$ 6.07 & 68.73 $\pm$ 5.66 & 64.80 $\pm$ 4.65 & 73.87 $\pm$ 9.50 \\
Thumb-Star & 81.00 $\pm$ 4.58 & 63.75 $\pm$ 3.77 & 76.80 $\pm$ 5.38 & 76.67 $\pm$ 3.93 & 73.13 $\pm$ 3.60 & 72.47 $\pm$ 0.99 & 77.33 $\pm$ 3.93 \\
Full-Graph + KL & 94.67 $\pm$ 1.15 & 72.17 $\pm$ 2.57 & 88.20 $\pm$ 1.06 & 86.13 $\pm$ 1.47 & 84.60 $\pm$ 0.92 & 79.53 $\pm$ 2.91 & 90.27 $\pm$ 1.70 \\
Thumb-Star + KL & 88.00 $\pm$ 1.00 & 70.33 $\pm$ 2.92 & 84.33 $\pm$ 2.58 & 83.60 $\pm$ 1.78 & 81.47 $\pm$ 1.85 & 77.47 $\pm$ 2.80 & 85.13 $\pm$ 2.30 \\
MST / Palm-Star + KL & 91.67 $\pm$ 2.89 & 71.17 $\pm$ 2.90 & 91.00 $\pm$ 2.51 & 88.40 $\pm$ 0.92 & 85.40 $\pm$ 1.80 & 82.33 $\pm$ 0.99 & 91.33 $\pm$ 0.83 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

### Healthy retention (%)

| Policy | Healthy B4 | Lock | Noise 0.5 | Noise 1 | Noise 2 | Noise 4 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | 100.00 ± 0.00 | 80.54 ± 0.56 | 87.31 ± 1.85 | 82.36 ± 3.00 | 75.28 ± 0.56 | 67.02 ± 2.20 | 101.02 ± 2.65 |
| Full-Graph-GNN | 100.00 ± 0.00 | 71.98 ± 3.16 | 89.31 ± 2.53 | 87.54 ± 2.40 | 81.02 ± 2.63 | 77.54 ± 5.28 | 92.71 ± 2.76 |
| Palm-Star | 100.00 ± 0.00 | 79.56 ± 8.37 | 95.55 ± 10.75 | 92.76 ± 8.36 | 91.11 ± 10.60 | 85.88 ± 9.29 | 97.20 ± 4.59 |
| Thumb-Star | 100.00 ± 0.00 | 78.70 ± 0.41 | 94.78 ± 2.06 | 94.68 ± 1.83 | 90.37 ± 4.01 | 89.61 ± 3.96 | 95.52 ± 2.74 |
| Full-Graph + KL | 100.00 ± 0.00 | 76.24 ± 3.07 | 93.17 ± 0.94 | 90.98 ± 0.52 | 89.37 ± 0.36 | 84.01 ± 2.59 | 95.35 ± 0.68 |
| Thumb-Star + KL | 100.00 ± 0.00 | 79.95 ± 3.99 | 95.83 ± 2.30 | 94.99 ± 1.04 | 92.57 ± 1.29 | 88.02 ± 2.55 | 96.73 ± 1.52 |
| MST / Palm-Star + KL | 100.00 ± 0.00 | 77.63 ± 1.33 | 99.29 ± 1.77 | 96.50 ± 2.97 | 93.19 ± 1.57 | 89.87 ± 2.55 | 99.69 ± 2.55 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B4 Healthy retention (\%) across three training seeds}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\hline
Policy & Healthy B4 & Lock & Noise 0.5 & Noise 1 & Noise 2 & Noise 4 & Dropout \\
\hline
Monolithic-MLP & 100.00 $\pm$ 0.00 & 80.54 $\pm$ 0.56 & 87.31 $\pm$ 1.85 & 82.36 $\pm$ 3.00 & 75.28 $\pm$ 0.56 & 67.02 $\pm$ 2.20 & 101.02 $\pm$ 2.65 \\
Full-Graph-GNN & 100.00 $\pm$ 0.00 & 71.98 $\pm$ 3.16 & 89.31 $\pm$ 2.53 & 87.54 $\pm$ 2.40 & 81.02 $\pm$ 2.63 & 77.54 $\pm$ 5.28 & 92.71 $\pm$ 2.76 \\
Palm-Star & 100.00 $\pm$ 0.00 & 79.56 $\pm$ 8.37 & 95.55 $\pm$ 10.75 & 92.76 $\pm$ 8.36 & 91.11 $\pm$ 10.60 & 85.88 $\pm$ 9.29 & 97.20 $\pm$ 4.59 \\
Thumb-Star & 100.00 $\pm$ 0.00 & 78.70 $\pm$ 0.41 & 94.78 $\pm$ 2.06 & 94.68 $\pm$ 1.83 & 90.37 $\pm$ 4.01 & 89.61 $\pm$ 3.96 & 95.52 $\pm$ 2.74 \\
Full-Graph + KL & 100.00 $\pm$ 0.00 & 76.24 $\pm$ 3.07 & 93.17 $\pm$ 0.94 & 90.98 $\pm$ 0.52 & 89.37 $\pm$ 0.36 & 84.01 $\pm$ 2.59 & 95.35 $\pm$ 0.68 \\
Thumb-Star + KL & 100.00 $\pm$ 0.00 & 79.95 $\pm$ 3.99 & 95.83 $\pm$ 2.30 & 94.99 $\pm$ 1.04 & 92.57 $\pm$ 1.29 & 88.02 $\pm$ 2.55 & 96.73 $\pm$ 1.52 \\
MST / Palm-Star + KL & 100.00 $\pm$ 0.00 & 77.63 $\pm$ 1.33 & 99.29 $\pm$ 1.77 & 96.50 $\pm$ 2.97 & 93.19 $\pm$ 1.57 & 89.87 $\pm$ 2.55 & 99.69 $\pm$ 2.55 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

### Per-seed absolute fault success

| Policy | Training seed | Healthy B4 | Lock | Noise 0.5 | Noise 1 | Noise 2 | Noise 4 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | 42 | 91.00 | 73.25 | 78.00 | 75.00 | 68.60 | 59.80 | 94.40 |
| Monolithic-MLP | 43 | 90.00 | 72.00 | 78.20 | 76.80 | 67.20 | 62.60 | 90.80 |
| Monolithic-MLP | 44 | 90.00 | 73.00 | 80.40 | 71.40 | 68.20 | 59.20 | 88.60 |
| Full-Graph-GNN | 42 | 84.00 | 59.50 | 74.00 | 73.80 | 66.40 | 64.60 | 77.20 |
| Full-Graph-GNN | 43 | 90.00 | 68.00 | 83.00 | 80.80 | 75.60 | 74.80 | 86.20 |
| Full-Graph-GNN | 44 | 92.00 | 64.00 | 80.60 | 78.20 | 73.60 | 66.80 | 83.20 |
| Palm-Star | 42 | 83.00 | 60.00 | 72.60 | 71.80 | 67.80 | 65.60 | 77.00 |
| Palm-Star | 43 | 84.00 | 65.25 | 76.80 | 75.20 | 74.80 | 69.00 | 81.40 |
| Palm-Star | 44 | 62.00 | 55.00 | 66.80 | 63.40 | 63.60 | 59.80 | 63.20 |
| Thumb-Star | 42 | 77.00 | 60.25 | 73.40 | 74.40 | 73.00 | 72.00 | 75.80 |
| Thumb-Star | 43 | 86.00 | 67.75 | 83.00 | 81.20 | 76.80 | 73.60 | 81.80 |
| Thumb-Star | 44 | 80.00 | 63.25 | 74.00 | 74.40 | 69.60 | 71.80 | 74.40 |
| Full-Graph + KL | 42 | 94.00 | 75.00 | 88.60 | 85.60 | 83.80 | 80.80 | 89.00 |
| Full-Graph + KL | 43 | 94.00 | 70.00 | 87.00 | 85.00 | 84.40 | 76.20 | 89.60 |
| Full-Graph + KL | 44 | 96.00 | 71.50 | 89.00 | 87.80 | 85.60 | 81.60 | 92.20 |
| Thumb-Star + KL | 42 | 87.00 | 73.50 | 83.60 | 81.60 | 80.40 | 76.60 | 82.80 |
| Thumb-Star + KL | 43 | 89.00 | 69.75 | 87.20 | 85.00 | 83.60 | 80.60 | 87.40 |
| Thumb-Star + KL | 44 | 88.00 | 67.75 | 82.20 | 84.20 | 80.40 | 75.20 | 85.20 |
| MST / Palm-Star + KL | 42 | 95.00 | 74.25 | 93.40 | 88.60 | 87.20 | 82.80 | 92.00 |
| MST / Palm-Star + KL | 43 | 90.00 | 68.50 | 91.20 | 89.20 | 85.40 | 83.00 | 90.40 |
| MST / Palm-Star + KL | 44 | 90.00 | 70.75 | 88.40 | 87.40 | 83.60 | 81.20 | 91.60 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B4 per-training-seed success percentages}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\hline
Policy & Training seed & Healthy B4 & Lock & Noise 0.5 & Noise 1 & Noise 2 & Noise 4 & Dropout \\
\hline
Monolithic-MLP & 42 & 91.00 & 73.25 & 78.00 & 75.00 & 68.60 & 59.80 & 94.40 \\
Monolithic-MLP & 43 & 90.00 & 72.00 & 78.20 & 76.80 & 67.20 & 62.60 & 90.80 \\
Monolithic-MLP & 44 & 90.00 & 73.00 & 80.40 & 71.40 & 68.20 & 59.20 & 88.60 \\
Full-Graph-GNN & 42 & 84.00 & 59.50 & 74.00 & 73.80 & 66.40 & 64.60 & 77.20 \\
Full-Graph-GNN & 43 & 90.00 & 68.00 & 83.00 & 80.80 & 75.60 & 74.80 & 86.20 \\
Full-Graph-GNN & 44 & 92.00 & 64.00 & 80.60 & 78.20 & 73.60 & 66.80 & 83.20 \\
Palm-Star & 42 & 83.00 & 60.00 & 72.60 & 71.80 & 67.80 & 65.60 & 77.00 \\
Palm-Star & 43 & 84.00 & 65.25 & 76.80 & 75.20 & 74.80 & 69.00 & 81.40 \\
Palm-Star & 44 & 62.00 & 55.00 & 66.80 & 63.40 & 63.60 & 59.80 & 63.20 \\
Thumb-Star & 42 & 77.00 & 60.25 & 73.40 & 74.40 & 73.00 & 72.00 & 75.80 \\
Thumb-Star & 43 & 86.00 & 67.75 & 83.00 & 81.20 & 76.80 & 73.60 & 81.80 \\
Thumb-Star & 44 & 80.00 & 63.25 & 74.00 & 74.40 & 69.60 & 71.80 & 74.40 \\
Full-Graph + KL & 42 & 94.00 & 75.00 & 88.60 & 85.60 & 83.80 & 80.80 & 89.00 \\
Full-Graph + KL & 43 & 94.00 & 70.00 & 87.00 & 85.00 & 84.40 & 76.20 & 89.60 \\
Full-Graph + KL & 44 & 96.00 & 71.50 & 89.00 & 87.80 & 85.60 & 81.60 & 92.20 \\
Thumb-Star + KL & 42 & 87.00 & 73.50 & 83.60 & 81.60 & 80.40 & 76.60 & 82.80 \\
Thumb-Star + KL & 43 & 89.00 & 69.75 & 87.20 & 85.00 & 83.60 & 80.60 & 87.40 \\
Thumb-Star + KL & 44 & 88.00 & 67.75 & 82.20 & 84.20 & 80.40 & 75.20 & 85.20 \\
MST / Palm-Star + KL & 42 & 95.00 & 74.25 & 93.40 & 88.60 & 87.20 & 82.80 & 92.00 \\
MST / Palm-Star + KL & 43 & 90.00 & 68.50 & 91.20 & 89.20 & 85.40 & 83.00 & 90.40 \\
MST / Palm-Star + KL & 44 & 90.00 & 70.75 & 88.40 & 87.40 & 83.60 & 81.20 & 91.60 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

### Paired fault differences

| Paired contrast | Healthy B4 | Lock | Noise 0.5 | Noise 1 | Noise 2 | Noise 4 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MST / Palm-Star + KL minus Monolithic-MLP | 1.33 ± 2.31 | -1.58 ± 2.32 | 12.13 ± 3.78 | 14.00 ± 1.83 | 17.40 ± 1.74 | 21.80 ± 1.31 | 0.07 ± 2.73 |
| MST / Palm-Star + KL minus Full-Graph + KL | -3.00 ± 3.61 | -1.00 ± 0.43 | 2.80 ± 2.96 | 2.27 ± 2.39 | 0.80 ± 2.71 | 2.80 ± 3.67 | 1.07 ± 1.81 |
| MST / Palm-Star + KL minus Thumb-Star + KL | 3.67 ± 3.79 | 0.83 ± 2.13 | 6.67 ± 2.93 | 4.80 ± 1.97 | 3.93 ± 2.58 | 4.87 ± 2.14 | 6.20 ± 3.10 |
| MST / Palm-Star + KL minus Palm-Star | 15.33 ± 11.37 | 11.08 ± 6.83 | 18.93 ± 3.95 | 18.27 ± 5.16 | 16.67 ± 5.26 | 17.53 ± 3.71 | 17.47 ± 9.93 |
| Full-Graph + KL minus Full-Graph-GNN | 6.00 ± 3.46 | 8.33 ± 6.79 | 9.00 ± 5.33 | 8.53 ± 3.91 | 12.73 ± 4.35 | 10.80 ± 8.17 | 8.07 ± 4.28 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B4 paired absolute-success differences, percentage points}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\hline
Paired contrast & Healthy B4 & Lock & Noise 0.5 & Noise 1 & Noise 2 & Noise 4 & Dropout \\
\hline
MST / Palm-Star + KL minus Monolithic-MLP & 1.33 $\pm$ 2.31 & -1.58 $\pm$ 2.32 & 12.13 $\pm$ 3.78 & 14.00 $\pm$ 1.83 & 17.40 $\pm$ 1.74 & 21.80 $\pm$ 1.31 & 0.07 $\pm$ 2.73 \\
MST / Palm-Star + KL minus Full-Graph + KL & -3.00 $\pm$ 3.61 & -1.00 $\pm$ 0.43 & 2.80 $\pm$ 2.96 & 2.27 $\pm$ 2.39 & 0.80 $\pm$ 2.71 & 2.80 $\pm$ 3.67 & 1.07 $\pm$ 1.81 \\
MST / Palm-Star + KL minus Thumb-Star + KL & 3.67 $\pm$ 3.79 & 0.83 $\pm$ 2.13 & 6.67 $\pm$ 2.93 & 4.80 $\pm$ 1.97 & 3.93 $\pm$ 2.58 & 4.87 $\pm$ 2.14 & 6.20 $\pm$ 3.10 \\
MST / Palm-Star + KL minus Palm-Star & 15.33 $\pm$ 11.37 & 11.08 $\pm$ 6.83 & 18.93 $\pm$ 3.95 & 18.27 $\pm$ 5.16 & 16.67 $\pm$ 5.26 & 17.53 $\pm$ 3.71 & 17.47 $\pm$ 9.93 \\
Full-Graph + KL minus Full-Graph-GNN & 6.00 $\pm$ 3.46 & 8.33 $\pm$ 6.79 & 9.00 $\pm$ 5.33 & 8.53 $\pm$ 3.91 & 12.73 $\pm$ 4.35 & 10.80 $\pm$ 8.17 & 8.07 $\pm$ 4.28 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Empirical Jacobian sensitivity

The same 240 archived healthy T1 states are used for every Block actor. Each source's off-source private blocks are stacked before taking its per-state Frobenius norm; states and sources are then averaged. Units are post-tanh action per frozen training SD before input clipping. The sampled Jacobian is not a global finite-fault or closed-loop Lipschitz certificate. All per-seed 6×6 private/tactile mean and RMS matrices remain in the fault log.

| Policy | Mean norm ± SD | RMS norm ± SD |
| --- | ---: | ---: |
| Monolithic-MLP | 1.317536 ± 0.054521 | 1.504832 ± 0.077253 |
| Full-Graph-GNN | 0.909356 ± 0.026160 | 1.074690 ± 0.036073 |
| Palm-Star | 0.506969 ± 0.026264 | 0.993854 ± 0.096827 |
| Thumb-Star | 0.718734 ± 0.009427 | 0.982357 ± 0.062988 |
| Full-Graph + KL | 0.893708 ± 0.095325 | 1.139832 ± 0.110360 |
| Thumb-Star + KL | 0.718161 ± 0.047811 | 0.975685 ± 0.126278 |
| MST / Palm-Star + KL | 0.548042 ± 0.027694 | 1.119355 ± 0.021186 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Block private-input off-source Jacobian norms}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrr}
\hline
Policy & Mean norm $\pm$ SD & RMS norm $\pm$ SD \\
\hline
Monolithic-MLP & 1.317536 $\pm$ 0.054521 & 1.504832 $\pm$ 0.077253 \\
Full-Graph-GNN & 0.909356 $\pm$ 0.026160 & 1.074690 $\pm$ 0.036073 \\
Palm-Star & 0.506969 $\pm$ 0.026264 & 0.993854 $\pm$ 0.096827 \\
Thumb-Star & 0.718734 $\pm$ 0.009427 & 0.982357 $\pm$ 0.062988 \\
Full-Graph + KL & 0.893708 $\pm$ 0.095325 & 1.139832 $\pm$ 0.110360 \\
Thumb-Star + KL & 0.718161 $\pm$ 0.047811 & 0.975685 $\pm$ 0.126278 \\
MST / Palm-Star + KL & 0.548042 $\pm$ 0.027694 & 1.119355 $\pm$ 0.021186 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Deployment budgets and measured response latency

Parameters count the deployed Actor only, including both Gaussian heads. Dense FLOPs count two operations per multiply-add; communication charges each active directed edge. Centralized observation transport is excluded from Monolithic's zero explicit-message count. The 1/3 message ratio compares MST with Full-Graph, while the approximately 1/13 parameter ratio compares one graph node with the monolithic controller; it is not a total-network ratio.

| Policy | Max-node / total params | Max-node / total FLOPs | Scalars/step | Bits/step | Bits/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | 184,104 / 184,104 | 356,352 / 356,352 | 0 | 0 | 0 |
| Full-Graph-GNN | 14,042 / 84,252 | 27,008 / 162,048 | 480 | 15360 | 384,000 |
| Palm-Star | 14,042 / 84,252 | 27,008 / 162,048 | 160 | 5120 | 128,000 |
| Thumb-Star | 14,042 / 84,252 | 27,008 / 162,048 | 160 | 5120 | 128,000 |
| Adjacent-Chain | 14,042 / 84,252 | 27,008 / 162,048 | 160 | 5120 | 128,000 |
| No-Comm | 11,978 / 71,868 | 22,912 / 137,472 | 0 | 0 | 0 |
| Full-Graph + KL | 14,042 / 84,252 | 27,008 / 162,048 | 480 | 15360 | 384,000 |
| Thumb-Star + KL | 14,042 / 84,252 | 27,008 / 162,048 | 160 | 5120 | 128,000 |
| MST / Palm-Star + KL | 14,042 / 84,252 | 27,008 / 162,048 | 160 | 5120 | 128,000 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Actor deployment resources at official 25 Hz}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Policy & Max-node / total params & Max-node / total FLOPs & Scalars/step & Bits/step & Bits/s \\
\hline
Monolithic-MLP & 184,104 / 184,104 & 356,352 / 356,352 & 0 & 0 & 0 \\
Full-Graph-GNN & 14,042 / 84,252 & 27,008 / 162,048 & 480 & 15360 & 384,000 \\
Palm-Star & 14,042 / 84,252 & 27,008 / 162,048 & 160 & 5120 & 128,000 \\
Thumb-Star & 14,042 / 84,252 & 27,008 / 162,048 & 160 & 5120 & 128,000 \\
Adjacent-Chain & 14,042 / 84,252 & 27,008 / 162,048 & 160 & 5120 & 128,000 \\
No-Comm & 11,978 / 71,868 & 22,912 / 137,472 & 0 & 0 & 0 \\
Full-Graph + KL & 14,042 / 84,252 & 27,008 / 162,048 & 480 & 15360 & 384,000 \\
Thumb-Star + KL & 14,042 / 84,252 & 27,008 / 162,048 & 160 & 5120 & 128,000 \\
MST / Palm-Star + KL & 14,042 / 84,252 & 27,008 / 162,048 & 160 & 5120 & 128,000 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Node accounting for Monolithic-MLP.

| Node | Allocated params | Useful params | Dense FLOPs | Useful FLOPs |
| --- | ---: | ---: | ---: | ---: |
| monolithic | 184104 | 184104 | 356352 | 356352 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Allocated and useful per-node actor costs}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\hline
Node & Allocated params & Useful params & Dense FLOPs & Useful FLOPs \\
\hline
monolithic & 184104 & 184104 & 356352 & 356352 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Node accounting for Full-Graph-GNN, Palm-Star, Thumb-Star, Adjacent-Chain, Full-Graph + KL, Thumb-Star + KL, MST / Palm-Star + KL.

| Node | Allocated params | Useful params | Dense FLOPs | Useful FLOPs |
| --- | ---: | ---: | ---: | ---: |
| thumb | 14042 | 13850 | 27008 | 26624 |
| ff | 14042 | 13590 | 27008 | 26368 |
| mf | 14042 | 13590 | 27008 | 26368 |
| rf | 14042 | 13590 | 27008 | 26368 |
| lf | 14042 | 13912 | 27008 | 26880 |
| palm_wrist | 14042 | 12628 | 27008 | 24576 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Allocated and useful per-node actor costs}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\hline
Node & Allocated params & Useful params & Dense FLOPs & Useful FLOPs \\
\hline
thumb & 14042 & 13850 & 27008 & 26624 \\
ff & 14042 & 13590 & 27008 & 26368 \\
mf & 14042 & 13590 & 27008 & 26368 \\
rf & 14042 & 13590 & 27008 & 26368 \\
lf & 14042 & 13912 & 27008 & 26880 \\
palm\_wrist & 14042 & 12628 & 27008 & 24576 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Node accounting for No-Comm.

| Node | Allocated params | Useful params | Dense FLOPs | Useful FLOPs |
| --- | ---: | ---: | ---: | ---: |
| thumb | 11978 | 11786 | 22912 | 22528 |
| ff | 11978 | 11526 | 22912 | 22272 |
| mf | 11978 | 11526 | 22912 | 22272 |
| rf | 11978 | 11526 | 22912 | 22272 |
| lf | 11978 | 11848 | 22912 | 22784 |
| palm_wrist | 11978 | 10564 | 22912 | 20480 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Allocated and useful per-node actor costs}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\hline
Node & Allocated params & Useful params & Dense FLOPs & Useful FLOPs \\
\hline
thumb & 11978 & 11786 & 22912 & 22528 \\
ff & 11978 & 11526 & 22912 & 22272 \\
mf & 11978 & 11526 & 22912 & 22272 \\
rf & 11978 & 11526 & 22912 & 22272 \\
lf & 11978 & 11848 & 22912 & 22784 \\
palm\_wrist & 11978 & 10564 & 22912 & 20480 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Latency is synchronized eager Actor-only batch-1 inference on already normalized device-resident inputs, measured with the same scope and device for every model. It excludes observation preparation, host transfers, simulation and training. Hardware, warmups and repeats are recorded per checkpoint.

| Task | Policy | CPU ms ± SD | GPU ms ± SD |
| --- | ---: | ---: | ---: |
| BlockRotateZ | Monolithic-MLP | 0.022799 ± 0.000037 | 0.046273 ± 0.000348 |
| BlockRotateZ | Full-Graph-GNN | 0.041287 ± 0.000085 | 0.115286 ± 0.001433 |
| BlockRotateZ | Palm-Star | 0.041014 ± 0.000415 | 0.114264 ± 0.001118 |
| BlockRotateZ | Thumb-Star | 0.041057 ± 0.000056 | 0.114259 ± 0.000852 |
| BlockRotateZ | Adjacent-Chain | 0.041100 ± 0.000072 | 0.114203 ± 0.001827 |
| BlockRotateZ | No-Comm | 0.028014 ± 0.000102 | 0.079555 ± 0.000919 |
| BlockRotateZ | Full-Graph + KL | 0.043454 ± 0.000143 | 0.120256 ± 0.001053 |
| BlockRotateZ | Thumb-Star + KL | 0.042961 ± 0.000326 | 0.118456 ± 0.000594 |
| BlockRotateZ | MST / Palm-Star + KL | 0.043081 ± 0.000118 | 0.119129 ± 0.002184 |
| EggRotate | Monolithic-MLP | 0.023164 ± 0.000689 | 0.047215 ± 0.002313 |
| EggRotate | Full-Graph-GNN | 0.042320 ± 0.001769 | 0.119073 ± 0.002884 |
| EggRotate | Palm-Star | 0.041893 ± 0.001233 | 0.115234 ± 0.002548 |
| EggRotate | Thumb-Star | 0.041763 ± 0.000621 | 0.116978 ± 0.000833 |
| EggRotate | Adjacent-Chain | 0.041822 ± 0.001220 | 0.117506 ± 0.003059 |
| EggRotate | No-Comm | 0.029141 ± 0.000764 | 0.082098 ± 0.003330 |
| EggRotate | Thumb-Star + KL | 0.043059 ± 0.000046 | 0.119709 ± 0.002043 |
| EggRotate | MST / Palm-Star + KL | 0.043055 ± 0.000201 | 0.119296 ± 0.002278 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Same-device actor response latency}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrr}
\hline
Task & Policy & CPU ms $\pm$ SD & GPU ms $\pm$ SD \\
\hline
BlockRotateZ & Monolithic-MLP & 0.022799 $\pm$ 0.000037 & 0.046273 $\pm$ 0.000348 \\
BlockRotateZ & Full-Graph-GNN & 0.041287 $\pm$ 0.000085 & 0.115286 $\pm$ 0.001433 \\
BlockRotateZ & Palm-Star & 0.041014 $\pm$ 0.000415 & 0.114264 $\pm$ 0.001118 \\
BlockRotateZ & Thumb-Star & 0.041057 $\pm$ 0.000056 & 0.114259 $\pm$ 0.000852 \\
BlockRotateZ & Adjacent-Chain & 0.041100 $\pm$ 0.000072 & 0.114203 $\pm$ 0.001827 \\
BlockRotateZ & No-Comm & 0.028014 $\pm$ 0.000102 & 0.079555 $\pm$ 0.000919 \\
BlockRotateZ & Full-Graph + KL & 0.043454 $\pm$ 0.000143 & 0.120256 $\pm$ 0.001053 \\
BlockRotateZ & Thumb-Star + KL & 0.042961 $\pm$ 0.000326 & 0.118456 $\pm$ 0.000594 \\
BlockRotateZ & MST / Palm-Star + KL & 0.043081 $\pm$ 0.000118 & 0.119129 $\pm$ 0.002184 \\
EggRotate & Monolithic-MLP & 0.023164 $\pm$ 0.000689 & 0.047215 $\pm$ 0.002313 \\
EggRotate & Full-Graph-GNN & 0.042320 $\pm$ 0.001769 & 0.119073 $\pm$ 0.002884 \\
EggRotate & Palm-Star & 0.041893 $\pm$ 0.001233 & 0.115234 $\pm$ 0.002548 \\
EggRotate & Thumb-Star & 0.041763 $\pm$ 0.000621 & 0.116978 $\pm$ 0.000833 \\
EggRotate & Adjacent-Chain & 0.041822 $\pm$ 0.001220 & 0.117506 $\pm$ 0.003059 \\
EggRotate & No-Comm & 0.029141 $\pm$ 0.000764 & 0.082098 $\pm$ 0.003330 \\
EggRotate & Thumb-Star + KL & 0.043059 $\pm$ 0.000046 & 0.119709 $\pm$ 0.002043 \\
EggRotate & MST / Palm-Star + KL & 0.043055 $\pm$ 0.000201 & 0.119296 $\pm$ 0.002278 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Interaction and reused-teacher accounting

| Quantity | Interactions |
| --- | ---: |
| New T3 student training | 13,000,000 |
| New T3 internal validation/holdout | 2,795,000 |
| New T3 frozen B4/B5 evaluation | 2,630,000 |
| Total new T3 environment interactions | 18,425,000 |
| Reused T2 student training | 2,000,000 |
| Reused T2 internal validation/holdout | 430,000 |
| Reused archived frozen evaluations | 4,180,000 |
| Unique existing teachers used by KL | 6,000,000 |
| Inherited T1 topology-design teachers (overlaps KL teachers) | 6,000,000 |
| Logical teacher references across 15 students (not new steps) | 15,000,000 |
| All 15 students' training interactions | 15,000,000 |
| Archived Phase 1 baseline actor training in this cohort | 36,000,000 |
| Distinct training interactions of all 51 cohort actors | 51,000,000 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{T3 interaction ledger}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lr}
\hline
Quantity & Interactions \\
\hline
New T3 student training & 13,000,000 \\
New T3 internal validation/holdout & 2,795,000 \\
New T3 frozen B4/B5 evaluation & 2,630,000 \\
Total new T3 environment interactions & 18,425,000 \\
Reused T2 student training & 2,000,000 \\
Reused T2 internal validation/holdout & 430,000 \\
Reused archived frozen evaluations & 4,180,000 \\
Unique existing teachers used by KL & 6,000,000 \\
Inherited T1 topology-design teachers (overlaps KL teachers) & 6,000,000 \\
Logical teacher references across 15 students (not new steps) & 15,000,000 \\
All 15 students' training interactions & 15,000,000 \\
Archived Phase 1 baseline actor training in this cohort & 36,000,000 \\
Distinct training interactions of all 51 cohort actors & 51,000,000 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

The 13 new runs used 1,609,400 gradient batches. Their logged elapsed times sum to 1.716 hours, including internal evaluation; concurrent jobs mean this sum is not host elapsed time. Each KL cell reports 1M inherited same-seed teacher interactions plus 1M student interactions. Teachers are shared across ablations. The six unique teachers are also the teachers used for T1 graph design, so these inherited categories overlap and must not be added as fresh training. Baseline Phase 1 training is archival and is not charged as new T3 work.

The full comparison cohort contains 36 archived Phase 1 baseline actors and 15 KL students. Summing each distinct checkpoint's verified `actor_training_steps` gives 36M historical baseline training interactions plus 15M student training interactions, or 51M distinct cohort actor-training interactions. The six KL/design teachers are already among those baseline checkpoints and add no extra actor-training interactions to that total. This total describes actor training, not uncounted historical baseline validation. T2 Run 1 and Run 4 (spectral normalization) are outside this 51-actor cohort; their separate experiment costs are retained in the [accepted T2 report](summary_t2.md).

Topology-design provenance is taken from the T3 manifest and frozen T1 calibration. The unchanged trainer writes `sample_budget.topology_design_inherited_teacher_steps=0` when its topology name is the canonical `palm_star`; its older field recognizes the explicit `jacobian_mst_block` alias used by the reused T2 student. This naming detail does not mean that the new Palm-Star/MST cells have no inherited design cost. Their manifest records the three 1M-step same-task teachers used for graph design, shared by the three seeds. Across both tasks the inherited design history is 6M teacher interactions, exactly overlapping the six existing KL teachers. These are neither six additional new runs nor a cost to add once per student. Frozen training logs are retained unchanged.

## Separate T2 spectral-normalization ablation

This section retains the accepted seed-42 results unchanged. It is not a three-seed T3 comparison, and the absence of benefit does not prove that structural sparsity is universally sufficient for fault tolerance.

| Actor | B5 healthy % | B4 healthy % | Noise 4 success % | Noise 4 retention % | Private norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| MST + KL | 81.00 | 95.00 | 82.80 | 87.16 | 0.523294 |
| MST + KL + SN | 80.00 | 90.00 | 75.20 | 83.56 | 0.481099 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{T2 seed-42 spectral ablation only}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Actor & B5 healthy \% & B4 healthy \% & Noise 4 success \% & Noise 4 retention \% & Private norm \\
\hline
MST + KL & 81.00 & 95.00 & 82.80 & 87.16 & 0.523294 \\
MST + KL + SN & 80.00 & 90.00 & 75.20 & 83.56 & 0.481099 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Measured interpretation and figures

On BlockRotateZ, MST/Palm-Star + KL has higher mean B5 success than Thumb-Star + KL: paired difference 5.33 ± 2.52 pp. A positive palm-minus-thumb difference holds in 3/3 training seeds. This agrees with the T1 lower palm cut across all measured seeds.

On EggRotate, MST/Palm-Star + KL has lower mean B5 success than Thumb-Star + KL: paired difference -1.33 ± 3.21 pp. A positive palm-minus-thumb difference holds in 1/3 training seeds. The lower T1 palm cut does not imply a stable per-seed success ordering in this experiment.

Against Monolithic-MLP, MST/Palm-Star + KL has higher mean absolute B4 success in 6/7 conditions (including healthy). Conditions with lower means: Lock. At noise σ=4, the paired difference is 21.80 ± 1.31 pp. These descriptive three-seed outcomes do not establish universal dominance.

Against Full-Graph + KL, MST/Palm-Star + KL has higher mean absolute B4 success in 5/7 conditions (including healthy). Conditions with lower means: Healthy, Lock. At noise σ=4, the paired difference is 2.80 ± 3.67 pp. These descriptive three-seed outcomes do not establish universal dominance.

Figure 6 uses the frozen T1 RMS coupling scores and only the five Phase 1 graph baselines; Monolithic is not assigned an invented graph cut. The derived MST equals the existing Palm-Star in both tasks. The historical mean-norm sensitivity is retained in the T1 log but does not select T3 graphs. Figure 7 uses B4 healthy and faults on its left, and the distinct B5 healthy schedule plus B4 σ=4 on its right.

![Theory cut alignment](figures/fig6_theory_cut_alignment.png)

[Single-page PDF](figures/fig6_theory_cut_alignment.pdf)

![Closed-loop comparison](figures/fig7_closed_loop_showdown.png)

[Single-page PDF](figures/fig7_closed_loop_showdown.pdf)

## Reproducibility

Rebuild this report and both figures with `uv run python scripts/t3_render_results.py` after the complete evaluation and profiling logs exist. LaTeX tables require `graphicx` for `\resizebox`. Figure sidecars record source and output SHA256 hashes, the exact plotted values, 300 DPI metadata, and one-page PDF checks. All inherited b0-b5, t1 and t2 artifacts remain unchanged.

[B5 matrix](logs/t3_matrix.json) · [Fault outcomes and Jacobians](logs/t3_fault_tolerance.json) · [Training inventory](logs/t3_training_manifest.json) · [T1 calibration](logs/t1_jacobian_topology.json) · [T2 ablation](logs/t2_seed42_gate.json)
