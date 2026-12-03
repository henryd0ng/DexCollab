# DexCollab · Route B results

The final frozen evaluation ran 72 official Shadow Hand checkpoints for 100 episodes each (reset seeds 420000000–420000099). The deterministic mean action was applied at every 25 Hz decision. Success is the official final-step flag at step 100. S grants all nodes object pose and goal. H grants them only to the palm/wrist. S masked also zeros native touch at the actor. All conditions retain native MuJoCo contact physics.

On BlockRotateZ with shared goals and native touch, Monolithic-MLP reached **84.0%** and Full-Graph-GNN reached **77.7%**. Palm-Hub-Star and Thumb-Star reached 69.0% and 71.7%. Adjacent-Chain reached 61.0% and No-Comm reached 60.7%.

## Centralized learnability gate

The three B2 runs used different budgets while establishing learnability. The B2 reload and B5 columns use independent fixed evaluation schedules. Ratios are successful / total episodes.

| Reward | Seed | Training steps | Train holdout | B2 reload | B5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 42 | 51,200 | 8/100 | — | 10/100 |
| Sparse | 42 | 588,800 | 75/100 | 73/100 | 68/100 |
| Sparse | 43 | 716,800 | 84/100 | 260/300 | 81/100 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B2 centralized gate}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Reward & Seed & Training steps & Train holdout & B2 reload & B5 \\
\hline
Dense & 42 & 51,200 & 8/100 & — & 10/100 \\
Sparse & 42 & 588,800 & 75/100 & 73/100 & 68/100 \\
Sparse & 43 & 716,800 & 84/100 & 260/300 & 81/100 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Fixed-budget policy comparisons

Each matrix run used 1,000,000 training interactions. Percentages are means ± sample SD across independent training seeds. The three entries in the B5 seed column follow seed order 42 / 43 / 44. AUC integrates logged validation success over training interactions and divides by the full budget. The LaTeX tables use the graphicx package.

### BlockRotateZ

| Model | Condition | Train holdout (%) | B5 (%) | B5 by seed (%) | Validation AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | S | 89.0 ± 6.1 | 84.0 ± 3.5 | 86 / 86 / 80 | 0.671 ± 0.025 |
| Full-Graph-GNN | S | 80.0 ± 1.0 | 77.7 ± 1.5 | 76 / 78 / 79 | 0.584 ± 0.042 |
| Palm-Hub-Star | S | 73.0 ± 8.2 | 69.0 ± 4.4 | 72 / 71 / 64 | 0.555 ± 0.022 |
| Thumb-Star | S | 75.0 ± 3.6 | 71.7 ± 5.0 | 71 / 77 / 67 | 0.556 ± 0.039 |
| Adjacent-Chain | S | 62.7 ± 9.3 | 61.0 ± 2.6 | 59 / 60 / 64 | 0.499 ± 0.037 |
| No-Comm | S | 59.7 ± 7.2 | 60.7 ± 8.1 | 57 / 70 / 55 | 0.473 ± 0.073 |
| Full-Graph-GNN | H | 79.3 ± 5.1 | 73.7 ± 3.1 | 71 / 73 / 77 | 0.572 ± 0.054 |
| Palm-Hub-Star | H | 74.7 ± 10.5 | 72.0 ± 6.2 | 77 / 65 / 74 | 0.550 ± 0.016 |
| Thumb-Star | H | 72.0 ± 14.1 | 69.7 ± 9.9 | 63 / 65 / 81 | 0.442 ± 0.063 |
| Adjacent-Chain | H | 74.0 ± 20.8 | 69.3 ± 17.7 | 78 / 49 / 81 | 0.492 ± 0.078 |
| No-Comm | H | 21.0 ± 4.4 | 21.0 ± 5.3 | 19 / 17 / 27 | 0.168 ± 0.036 |
| Monolithic-MLP | S masked | 84.3 ± 5.1 | 74.7 ± 3.1 | 74 / 78 / 72 | 0.610 ± 0.040 |
| Full-Graph-GNN | S masked | 70.7 ± 9.0 | 68.7 ± 2.9 | 72 / 67 / 67 | 0.515 ± 0.043 |
| Palm-Hub-Star | S masked | 60.7 ± 7.6 | 60.7 ± 4.7 | 57 / 66 / 59 | 0.474 ± 0.071 |
| Thumb-Star | S masked | 73.3 ± 2.3 | 68.3 ± 4.0 | 64 / 72 / 69 | 0.495 ± 0.043 |
| Adjacent-Chain | S masked | 58.3 ± 3.5 | 53.3 ± 4.7 | 48 / 57 / 55 | 0.430 ± 0.053 |
| No-Comm | S masked | 57.7 ± 7.8 | 50.3 ± 7.6 | 57 / 42 / 52 | 0.402 ± 0.020 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{BlockRotateZ fixed-budget policy comparison}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Model & Condition & Train holdout (\%) & B5 (\%) & B5 by seed (\%) & Validation AUC \\
\hline
Monolithic-MLP & S & 89.0 $\pm$ 6.1 & 84.0 $\pm$ 3.5 & 86 / 86 / 80 & 0.671 $\pm$ 0.025 \\
Full-Graph-GNN & S & 80.0 $\pm$ 1.0 & 77.7 $\pm$ 1.5 & 76 / 78 / 79 & 0.584 $\pm$ 0.042 \\
Palm-Hub-Star & S & 73.0 $\pm$ 8.2 & 69.0 $\pm$ 4.4 & 72 / 71 / 64 & 0.555 $\pm$ 0.022 \\
Thumb-Star & S & 75.0 $\pm$ 3.6 & 71.7 $\pm$ 5.0 & 71 / 77 / 67 & 0.556 $\pm$ 0.039 \\
Adjacent-Chain & S & 62.7 $\pm$ 9.3 & 61.0 $\pm$ 2.6 & 59 / 60 / 64 & 0.499 $\pm$ 0.037 \\
No-Comm & S & 59.7 $\pm$ 7.2 & 60.7 $\pm$ 8.1 & 57 / 70 / 55 & 0.473 $\pm$ 0.073 \\
Full-Graph-GNN & H & 79.3 $\pm$ 5.1 & 73.7 $\pm$ 3.1 & 71 / 73 / 77 & 0.572 $\pm$ 0.054 \\
Palm-Hub-Star & H & 74.7 $\pm$ 10.5 & 72.0 $\pm$ 6.2 & 77 / 65 / 74 & 0.550 $\pm$ 0.016 \\
Thumb-Star & H & 72.0 $\pm$ 14.1 & 69.7 $\pm$ 9.9 & 63 / 65 / 81 & 0.442 $\pm$ 0.063 \\
Adjacent-Chain & H & 74.0 $\pm$ 20.8 & 69.3 $\pm$ 17.7 & 78 / 49 / 81 & 0.492 $\pm$ 0.078 \\
No-Comm & H & 21.0 $\pm$ 4.4 & 21.0 $\pm$ 5.3 & 19 / 17 / 27 & 0.168 $\pm$ 0.036 \\
Monolithic-MLP & S masked & 84.3 $\pm$ 5.1 & 74.7 $\pm$ 3.1 & 74 / 78 / 72 & 0.610 $\pm$ 0.040 \\
Full-Graph-GNN & S masked & 70.7 $\pm$ 9.0 & 68.7 $\pm$ 2.9 & 72 / 67 / 67 & 0.515 $\pm$ 0.043 \\
Palm-Hub-Star & S masked & 60.7 $\pm$ 7.6 & 60.7 $\pm$ 4.7 & 57 / 66 / 59 & 0.474 $\pm$ 0.071 \\
Thumb-Star & S masked & 73.3 $\pm$ 2.3 & 68.3 $\pm$ 4.0 & 64 / 72 / 69 & 0.495 $\pm$ 0.043 \\
Adjacent-Chain & S masked & 58.3 $\pm$ 3.5 & 53.3 $\pm$ 4.7 & 48 / 57 / 55 & 0.430 $\pm$ 0.053 \\
No-Comm & S masked & 57.7 $\pm$ 7.8 & 50.3 $\pm$ 7.6 & 57 / 42 / 52 & 0.402 $\pm$ 0.020 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

### EggRotate

| Model | Condition | Train holdout (%) | B5 (%) | B5 by seed (%) | Validation AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | S | 93.0 ± 2.6 | 94.3 ± 0.6 | 94 / 94 / 95 | 0.528 ± 0.016 |
| Full-Graph-GNN | S | 88.7 ± 3.5 | 90.7 ± 2.5 | 91 / 88 / 93 | 0.452 ± 0.036 |
| Palm-Hub-Star | S | 81.7 ± 4.2 | 82.0 ± 1.0 | 83 / 82 / 81 | 0.413 ± 0.021 |
| Thumb-Star | S | 76.7 ± 2.3 | 78.0 ± 6.0 | 78 / 72 / 84 | 0.353 ± 0.007 |
| Adjacent-Chain | S | 67.0 ± 2.6 | 68.3 ± 1.2 | 67 / 69 / 69 | 0.277 ± 0.035 |
| No-Comm | S | 47.0 ± 2.6 | 44.7 ± 6.7 | 37 / 49 / 48 | 0.173 ± 0.041 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{EggRotate fixed-budget policy comparison}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Model & Condition & Train holdout (\%) & B5 (\%) & B5 by seed (\%) & Validation AUC \\
\hline
Monolithic-MLP & S & 93.0 $\pm$ 2.6 & 94.3 $\pm$ 0.6 & 94 / 94 / 95 & 0.528 $\pm$ 0.016 \\
Full-Graph-GNN & S & 88.7 $\pm$ 3.5 & 90.7 $\pm$ 2.5 & 91 / 88 / 93 & 0.452 $\pm$ 0.036 \\
Palm-Hub-Star & S & 81.7 $\pm$ 4.2 & 82.0 $\pm$ 1.0 & 83 / 82 / 81 & 0.413 $\pm$ 0.021 \\
Thumb-Star & S & 76.7 $\pm$ 2.3 & 78.0 $\pm$ 6.0 & 78 / 72 / 84 & 0.353 $\pm$ 0.007 \\
Adjacent-Chain & S & 67.0 $\pm$ 2.6 & 68.3 $\pm$ 1.2 & 67 / 69 / 69 & 0.277 $\pm$ 0.035 \\
No-Comm & S & 47.0 $\pm$ 2.6 & 44.7 $\pm$ 6.7 & 37 / 49 / 48 & 0.173 $\pm$ 0.041 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Paired tests of topology and visibility

Differences are computed within a training seed before averaging. Positive star-minus-chain values favor that star. For the gap change, a positive value means explicit communication gained value after hiding the goal or masking touch.

| Contrast | BlockRotateZ | EggRotate |
| --- | ---: | ---: |
| Palm-Hub-Star minus Adjacent-Chain (S) | 8.0 ± 7.0 | 13.7 ± 2.1 |
| Palm-Hub-Star minus Full-Graph-GNN (S) | -8.7 ± 5.7 | -8.7 ± 3.1 |
| Thumb-Star minus Adjacent-Chain (S) | 10.7 ± 7.1 | 9.7 ± 6.1 |
| Thumb-Star minus Full-Graph-GNN (S) | -6.0 ± 5.6 | -12.7 ± 3.5 |
| Full minus No-Comm (S) | 17.0 ± 8.2 | 46.0 ± 7.5 |
| Full minus No-Comm (H) | 52.7 ± 3.1 | — |
| Change in graph gap (H minus S) | 35.7 ± 11.2 | — |
| Full minus No-Comm (S masked) | 18.3 ± 5.8 | — |
| Change in graph gap (S masked minus S) | 1.3 ± 13.8 | — |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{B5 paired success differences (percentage points)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrr}
\hline
Contrast & BlockRotateZ & EggRotate \\
\hline
Palm-Hub-Star minus Adjacent-Chain (S) & 8.0 $\pm$ 7.0 & 13.7 $\pm$ 2.1 \\
Palm-Hub-Star minus Full-Graph-GNN (S) & -8.7 $\pm$ 5.7 & -8.7 $\pm$ 3.1 \\
Thumb-Star minus Adjacent-Chain (S) & 10.7 $\pm$ 7.1 & 9.7 $\pm$ 6.1 \\
Thumb-Star minus Full-Graph-GNN (S) & -6.0 $\pm$ 5.6 & -12.7 $\pm$ 3.5 \\
Full minus No-Comm (S) & 17.0 $\pm$ 8.2 & 46.0 $\pm$ 7.5 \\
Full minus No-Comm (H) & 52.7 $\pm$ 3.1 & — \\
Change in graph gap (H minus S) & 35.7 $\pm$ 11.2 & — \\
Full minus No-Comm (S masked) & 18.3 $\pm$ 5.8 & — \\
Change in graph gap (S masked minus S) & 1.3 $\pm$ 13.8 & — \\
\hline
\end{tabular}}
\end{table*}
```

</details>

On BlockRotateZ, restricting goal visibility changed the Full-minus-No-Comm gap by +35.7 percentage points, and masking touch changed it by +1.3. The corresponding original holdout changes were +38.0 and -7.3 points. The stars used 160 FP32 scalars per step against 480 in the full graph. No equivalence margin was preregistered.

After training on EggRotate, Full-Graph-GNN reached 90.7% (+13.0 points relative to BlockRotateZ). No-Comm reached 44.7% (-16.0 points). The geometries use different official rotation goals, so this comparison combines object geometry and task definition.

## H3 · Zero-shot faults on BlockRotateZ

Each cell gives **absolute success / healthy retention** in percent. For each frozen S/native checkpoint, fault success is divided by its own healthy success on identical episodes. Locks average four non-thumb fingers. Noise and dropout average five fingers before averaging training seeds. A retention above 100% is possible on these finite paired episodes.

| Model | Healthy | Lock | Noise 0.5 | Noise 1 | Noise 2 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monolithic-MLP | 90.3 / 100.0 | 72.8 / 80.5 | 78.9 / 87.3 | 74.4 / 82.4 | 68.0 / 75.3 | 91.3 / 101.0 |
| Full-Graph-GNN | 88.7 / 100.0 | 63.8 / 72.0 | 79.2 / 89.3 | 77.6 / 87.5 | 71.9 / 81.0 | 82.2 / 92.7 |
| Palm-Hub-Star | 76.3 / 100.0 | 60.1 / 79.6 | 72.1 / 95.5 | 70.1 / 92.8 | 68.7 / 91.1 | 73.9 / 97.2 |
| Thumb-Star | 81.0 / 100.0 | 63.7 / 78.7 | 76.8 / 94.8 | 76.7 / 94.7 | 73.1 / 90.4 | 77.3 / 95.5 |
| Adjacent-Chain | 66.3 / 100.0 | 55.2 / 83.3 | 64.3 / 97.0 | 64.0 / 96.5 | 61.7 / 93.1 | 65.3 / 98.6 |
| No-Comm | 63.0 / 100.0 | 50.4 / 80.9 | 62.5 / 99.4 | 61.3 / 97.5 | 61.1 / 97.6 | 60.2 / 95.8 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Frozen fault evaluation (absolute success / healthy retention, \%)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrr}
\hline
Model & Healthy & Lock & Noise 0.5 & Noise 1 & Noise 2 & Dropout \\
\hline
Monolithic-MLP & 90.3 / 100.0 & 72.8 / 80.5 & 78.9 / 87.3 & 74.4 / 82.4 & 68.0 / 75.3 & 91.3 / 101.0 \\
Full-Graph-GNN & 88.7 / 100.0 & 63.8 / 72.0 & 79.2 / 89.3 & 77.6 / 87.5 & 71.9 / 81.0 & 82.2 / 92.7 \\
Palm-Hub-Star & 76.3 / 100.0 & 60.1 / 79.6 & 72.1 / 95.5 & 70.1 / 92.8 & 68.7 / 91.1 & 73.9 / 97.2 \\
Thumb-Star & 81.0 / 100.0 & 63.7 / 78.7 & 76.8 / 94.8 & 76.7 / 94.7 & 73.1 / 90.4 & 77.3 / 95.5 \\
Adjacent-Chain & 66.3 / 100.0 & 55.2 / 83.3 & 64.3 / 97.0 & 64.0 / 96.5 & 61.7 / 93.1 & 65.3 / 98.6 \\
No-Comm & 63.0 / 100.0 & 50.4 / 80.9 & 62.5 / 99.4 & 61.3 / 97.5 & 61.1 / 97.6 & 60.2 / 95.8 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Retention difference versus Monolithic-MLP on the same seed and fault class, in percentage points (mean ± seed SD).

For the two stars and the chain, retention differences versus Monolithic-MLP ranged from -1.8 to +2.7 points on actuator locks, and from +15.1 to +17.8 at noise σ = 2.

| Graph policy | Lock | Noise 0.5 | Noise 1 | Noise 2 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full-Graph-GNN | -8.6 ± 3.7 | 2.0 ± 3.5 | 5.2 ± 0.7 | 5.7 ± 3.1 | -8.3 ± 3.4 |
| Palm-Hub-Star | -1.0 ± 8.0 | 8.2 ± 8.9 | 10.4 ± 10.8 | 15.8 ± 10.3 | -3.8 ± 7.2 |
| Thumb-Star | -1.8 ± 0.5 | 7.5 ± 3.7 | 12.3 ± 2.8 | 15.1 ± 4.1 | -5.5 ± 0.2 |
| Adjacent-Chain | 2.7 ± 5.5 | 9.7 ± 4.1 | 14.2 ± 3.0 | 17.8 ± 7.2 | -2.5 ± 1.4 |
| No-Comm | 0.4 ± 9.6 | 12.1 ± 2.3 | 15.1 ± 5.4 | 22.3 ± 4.7 | -5.3 ± 1.4 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Paired retention differences versus the centralized policy (percentage points)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Graph policy & Lock & Noise 0.5 & Noise 1 & Noise 2 & Dropout \\
\hline
Full-Graph-GNN & -8.6 $\pm$ 3.7 & 2.0 $\pm$ 3.5 & 5.2 $\pm$ 0.7 & 5.7 $\pm$ 3.1 & -8.3 $\pm$ 3.4 \\
Palm-Hub-Star & -1.0 $\pm$ 8.0 & 8.2 $\pm$ 8.9 & 10.4 $\pm$ 10.8 & 15.8 $\pm$ 10.3 & -3.8 $\pm$ 7.2 \\
Thumb-Star & -1.8 $\pm$ 0.5 & 7.5 $\pm$ 3.7 & 12.3 $\pm$ 2.8 & 15.1 $\pm$ 4.1 & -5.5 $\pm$ 0.2 \\
Adjacent-Chain & 2.7 $\pm$ 5.5 & 9.7 $\pm$ 4.1 & 14.2 $\pm$ 3.0 & 17.8 $\pm$ 7.2 & -2.5 $\pm$ 1.4 \\
No-Comm & 0.4 $\pm$ 9.6 & 12.1 $\pm$ 2.3 & 15.1 $\pm$ 5.4 & 22.3 $\pm$ 4.7 & -5.3 $\pm$ 1.4 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Interpret these relative scores alongside absolute success and the measured private-input Jacobians. The zero blocks describe one policy decision. Physical contact propagates changes through subsequent states. [Fault episodes](logs/b4_fault_tolerance.json) · [Sensitivity and probes](logs/b4_theory.json) · [Fault figure](figures/fig4_fault_tolerance.pdf)

## Deployment budgets

Shared/native BlockRotateZ actors. Parameter counts include the stochastic policy heads. FLOPs count two operations per dense multiply-add in the deterministic actor. Graph counts include executed padding. Each frozen checkpoint was timed for 1,000 synchronized batch-one forwards on the NVIDIA GeForce RTX 5060 Ti.

| Model | Max node / total params | Max node / total FLOPs | Bits / step | GPU ms |
| --- | ---: | ---: | ---: | ---: |
| Monolithic-MLP | 184,104 / 184,104 | 356,352 / 356,352 | 0 | 0.050 ± 0.001 |
| Full-Graph-GNN | 14,042 / 84,252 | 27,008 / 162,048 | 15,360 | 0.123 ± 0.001 |
| Palm-Hub-Star | 14,042 / 84,252 | 27,008 / 162,048 | 5,120 | 0.121 ± 0.002 |
| Thumb-Star | 14,042 / 84,252 | 27,008 / 162,048 | 5,120 | 0.120 ± 0.000 |
| Adjacent-Chain | 14,042 / 84,252 | 27,008 / 162,048 | 5,120 | 0.120 ± 0.001 |
| No-Comm | 11,978 / 71,868 | 22,912 / 137,472 | 0 | 0.084 ± 0.000 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Deterministic deployment budgets on the shared Block task}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\hline
Model & Max node / total params & Max node / total FLOPs & Bits / step & GPU ms \\
\hline
Monolithic-MLP & 184,104 / 184,104 & 356,352 / 356,352 & 0 & 0.050 $\pm$ 0.001 \\
Full-Graph-GNN & 14,042 / 84,252 & 27,008 / 162,048 & 15,360 & 0.123 $\pm$ 0.001 \\
Palm-Hub-Star & 14,042 / 84,252 & 27,008 / 162,048 & 5,120 & 0.121 $\pm$ 0.002 \\
Thumb-Star & 14,042 / 84,252 & 27,008 / 162,048 & 5,120 & 0.120 $\pm$ 0.000 \\
Adjacent-Chain & 14,042 / 84,252 & 27,008 / 162,048 & 5,120 & 0.120 $\pm$ 0.001 \\
No-Comm & 11,978 / 71,868 & 22,912 / 137,472 & 0 & 0.084 $\pm$ 0.000 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

## Interaction and time budgets

| Phase | Runs / cases | Train steps | Grad. batches | Eval steps | Sum hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 training | 3 | 1,356,800 | 166,000 | 330,000 | 0.218 |
| B2 frozen checks | 2 | 0 | 0 | 40,000 | 0.006 |
| BlockRotateZ matrix | 51 | 51,000,000 | 6,313,800 | 10,965,000 | 5.952 |
| EggRotate matrix | 18 | 18,000,000 | 2,228,400 | 3,870,000 | 2.408 |
| B4 frozen faults | 450 | 0 | 0 | 4,500,000 | 0.516 |
| B5 frozen reevaluation | 72 | 0 | 0 | 720,000 | 0.050 |

<details><summary>Copy LaTeX table</summary>

```latex
\begin{table*}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Route B run accounting}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrr}
\hline
Phase & Runs / cases & Train steps & Grad. batches & Eval steps & Sum hours \\
\hline
B2 training & 3 & 1,356,800 & 166,000 & 330,000 & 0.218 \\
B2 frozen checks & 2 & 0 & 0 & 40,000 & 0.006 \\
BlockRotateZ matrix & 51 & 51,000,000 & 6,313,800 & 10,965,000 & 5.952 \\
EggRotate matrix & 18 & 18,000,000 & 2,228,400 & 3,870,000 & 2.408 \\
B4 frozen faults & 450 & 0 & 0 & 4,500,000 & 0.516 \\
B5 frozen reevaluation & 72 & 0 & 0 & 720,000 & 0.050 \\
\hline
\end{tabular}}
\end{table*}
```

</details>

Hours sum recorded run durations. Training includes internal validation and holdout. Some processes ran concurrently. Profiling, probes, the B0 simulator benchmark and rendering are outside this table. An interrupted B3 attempt additionally consumed at least 307,200 training steps, 37,200 updates, 65,000 eval steps and 244.02 s through the last recorded validation.

## Interpretation and reproducibility

The historical dense B2 pilot first acquired a checkpoint fingerprint at B5. The evaluator compared the remaining 71 final files against SHA-256 values archived during training or earlier frozen evaluation.

The geometry comparison uses separately trained policies with the official goals and success criteria of each task. Three training seeds support descriptive differences. A shared evaluation episode schedule pairs conditions. It supplies no additional independent training replicates. The stars use a third of the full graph’s bandwidth. The masked-touch intervention determines the value of actor input under this training protocol; the held-out tactile probes measure predictive value for the next 40 ms rotation.

The matrix tables include per-condition AUC, maximum-node/total parameters and dense FLOPs, message bits per step and same-device actor latency. Each figure is available in PDF and 300 DPI PNG. [Block matrix and device profiles](b3_matrix.md) · [Egg matrix and profiles](b4_egg_matrix.md) · [Five figures](figures/) · [B2 gate reload](logs/b2_checkpoint_eval_s43.json) · [Frozen B5 outcomes and SHA-256 hashes](logs/b5_reevaluation.json)

Rebuild the report from the complete logs with `uv run python scripts/render_summary.py`. Run `uv run python scripts/evaluate_all.py` to check the checkpoint inventory and complete the frozen reevaluation.
