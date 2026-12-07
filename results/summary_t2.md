# T2 seed-42 theory-guided frozen evaluation

Status: complete; 8/8 comparison actors complete. Official 25 Hz, 100-step episodes, shared object/goal and native touch.

## T1 calibration and graph selection

The primary coupling is RMS Frobenius, so its square is mean Jacobian energy. The L2 cut sums squared missing directed blocks; L1 sums their RMS magnitudes. B5 success averages the three Phase 1 seeds and was not used to choose the graph.

| Task | Topology | L2 cut energy | L1 cut | B5 success (%) |
| --- | --- | ---: | ---: | ---: |
| BlockRotateZ | Full-Graph-GNN | 0.000000 | 0.000000 | 77.67 |
| BlockRotateZ | Palm-Hub-Star | 7.047716 | 11.659605 | 69.00 |
| BlockRotateZ | Thumb-Star | 8.146837 | 12.088416 | 71.67 |
| BlockRotateZ | Adjacent-Chain | 9.342414 | 13.086680 | 61.00 |
| BlockRotateZ | No-Comm | 13.610985 | 19.215884 | 60.67 |
| BlockRotateZ | Derived MST | 7.047716 | 11.659605 | — |
| EggRotate | Full-Graph-GNN | 0.000000 | 0.000000 | 90.67 |
| EggRotate | Palm-Hub-Star | 7.518049 | 11.887180 | 82.00 |
| EggRotate | Thumb-Star | 9.111135 | 12.292266 | 78.00 |
| EggRotate | Adjacent-Chain | 10.972027 | 13.763432 | 68.33 |
| EggRotate | No-Comm | 15.859175 | 20.140050 | 44.67 |
| EggRotate | Derived MST | 7.518049 | 11.887180 | — |

| Task | Primary ρ (L2 vs success) | Primary ρ (L1 vs success) | Historical own-replay mean-norm ρ |
| --- | ---: | ---: | ---: |
| BlockRotateZ | -0.900 | -0.900 | -1.000 |
| EggRotate | -1.000 | -1.000 | -1.000 |

Historical own-replay mean-norm sensitivity is a separately reported estimator, not the primary energy estimator or T2 graph selector. These five-topology correlations are descriptive and do not establish a universal success ordering or causal law.

BlockRotateZ MST (= Palm-Hub-Star): thumb–palm_wrist, ff–palm_wrist, mf–palm_wrist, rf–palm_wrist, lf–palm_wrist.
EggRotate MST (= Palm-Hub-Star): thumb–palm_wrist, ff–palm_wrist, mf–palm_wrist, rf–palm_wrist, lf–palm_wrist.

The Block RMS tree is an existing Phase 1 topology. Run 1 therefore retests that topology; it cannot demonstrate a gain from a novel graph. Full T1 matrices, seed-level cuts and sensitivity analyses are in [t1_jacobian_topology.json](logs/t1_jacobian_topology.json).

## Paired frozen outcomes

B5 healthy uses reset seeds 420000000–420000099. All fault columns and their healthy denominators use paired B4 seeds 240000000–240000099. Cells show absolute success / retention (%). Locks average four non-thumb fingers; noise and dropout average five fingers. The seed-42 comparison is descriptive, not a multi-seed claim.

| Actor | Healthy B5 | Healthy B4 | Lock | Noise 0.5 | Noise 1 | Noise 2 | Noise 4 | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1 · Monolithic-MLP | 86.00 | 91.00 | 73.25 / 80.49 | 78.00 / 85.71 | 75.00 / 82.42 | 68.60 / 75.38 | 59.80 / 65.71 | 94.40 / 103.74 |
| Phase 1 · Full-Graph-GNN | 76.00 | 84.00 | 59.50 / 70.83 | 74.00 / 88.10 | 73.80 / 87.86 | 66.40 / 79.05 | 64.60 / 76.90 | 77.20 / 91.90 |
| Phase 1 · Thumb-Star | 71.00 | 77.00 | 60.25 / 78.25 | 73.40 / 95.32 | 74.40 / 96.62 | 73.00 / 94.81 | 72.00 / 93.51 | 75.80 / 98.44 |
| Phase 1 · Palm-Hub-Star | 72.00 | 83.00 | 60.00 / 72.29 | 72.60 / 87.47 | 71.80 / 86.51 | 67.80 / 81.69 | 65.60 / 79.04 | 77.00 / 92.77 |
| Run 1 · MST | 70.00 | 75.00 | 61.25 / 81.67 | 68.60 / 91.47 | 64.60 / 86.13 | 62.80 / 83.73 | 56.20 / 74.93 | 72.60 / 96.80 |
| Run 2 · Thumb-Star + KL | 76.00 | 87.00 | 73.50 / 84.48 | 83.60 / 96.09 | 81.60 / 93.79 | 80.40 / 92.41 | 76.60 / 88.05 | 82.80 / 95.17 |
| Run 3 · MST + KL | 81.00 | 95.00 | 74.25 / 78.16 | 93.40 / 98.32 | 88.60 / 93.26 | 87.20 / 91.79 | 82.80 / 87.16 | 92.00 / 96.84 |
| Run 4 · MST + KL + SN | 80.00 | 90.00 | 70.75 / 78.61 | 87.00 / 96.67 | 87.00 / 96.67 | 81.40 / 90.44 | 75.20 / 83.56 | 87.20 / 96.89 |

Differences below are absolute-success percentage points (actor minus reference), computed on the same episode schedule. Positive favors the actor. Single-seed differences are descriptive.

| Actor | Reference | Healthy B5 Δ | Lock Δ | Noise 4 Δ | Dropout Δ |
| --- | --- | ---: | ---: | ---: | ---: |
| Run 1 · MST | Phase 1 · Monolithic-MLP | -16.00 | -12.00 | -3.60 | -21.80 |
| Run 1 · MST | Phase 1 · Full-Graph-GNN | -6.00 | +1.75 | -8.40 | -4.60 |
| Run 1 · MST | Phase 1 · Thumb-Star | -1.00 | +1.00 | -15.80 | -3.20 |
| Run 1 · MST | Phase 1 · Palm-Hub-Star | -2.00 | +1.25 | -9.40 | -4.40 |
| Run 2 · Thumb-Star + KL | Phase 1 · Monolithic-MLP | -10.00 | +0.25 | +16.80 | -11.60 |
| Run 2 · Thumb-Star + KL | Phase 1 · Full-Graph-GNN | +0.00 | +14.00 | +12.00 | +5.60 |
| Run 2 · Thumb-Star + KL | Phase 1 · Thumb-Star | +5.00 | +13.25 | +4.60 | +7.00 |
| Run 2 · Thumb-Star + KL | Phase 1 · Palm-Hub-Star | +4.00 | +13.50 | +11.00 | +5.80 |
| Run 3 · MST + KL | Phase 1 · Monolithic-MLP | -5.00 | +1.00 | +23.00 | -2.40 |
| Run 3 · MST + KL | Phase 1 · Full-Graph-GNN | +5.00 | +14.75 | +18.20 | +14.80 |
| Run 3 · MST + KL | Phase 1 · Thumb-Star | +10.00 | +14.00 | +10.80 | +16.20 |
| Run 3 · MST + KL | Phase 1 · Palm-Hub-Star | +9.00 | +14.25 | +17.20 | +15.00 |
| Run 4 · MST + KL + SN | Phase 1 · Monolithic-MLP | -6.00 | -2.50 | +15.40 | -7.20 |
| Run 4 · MST + KL + SN | Phase 1 · Full-Graph-GNN | +4.00 | +11.25 | +10.60 | +10.00 |
| Run 4 · MST + KL + SN | Phase 1 · Thumb-Star | +9.00 | +10.50 | +3.20 | +11.40 |
| Run 4 · MST + KL + SN | Phase 1 · Palm-Hub-Star | +8.00 | +10.75 | +9.60 | +10.20 |
| Run 4 · MST + KL + SN | Run 3 · MST + KL | -1.00 | -3.50 | -7.60 | -4.80 |

## Sensitivity, deployment budgets and latency

All Jacobians use the same 240 healthy states from the T1 48-episode training bank. Units are deterministic post-tanh action per frozen actor training SD before input clipping. Off-source means first stack all other recipient blocks for each source, take the norm per state, then average states and the six sources. RMS is reported separately. Full 6×6 private and tactile mean/RMS matrices are in the JSON log.

| Actor | Mean off-source norm | RMS off-source norm | Scalars/step | Total actor parameters | Max-node parameters | Max-node dense FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1 · Monolithic-MLP | 1.366004 | 1.536103 | 0 | 184104 | 184104 | 356352 |
| Phase 1 · Full-Graph-GNN | 0.891372 | 1.056635 | 480 | 84252 | 14042 | 27008 |
| Phase 1 · Thumb-Star | 0.711180 | 0.952843 | 160 | 84252 | 14042 | 27008 |
| Phase 1 · Palm-Hub-Star | 0.528874 | 1.098477 | 160 | 84252 | 14042 | 27008 |
| Run 1 · MST | 0.533522 | 1.068508 | 160 | 84252 | 14042 | 27008 |
| Run 2 · Thumb-Star + KL | 0.671568 | 0.880225 | 160 | 84252 | 14042 | 27008 |
| Run 3 · MST + KL | 0.523294 | 1.112448 | 160 | 84252 | 14042 | 27008 |
| Run 4 · MST + KL + SN | 0.481099 | 1.036476 | 160 | 84252 | 14042 | 27008 |

Dense FLOPs count two per matrix multiply-add. Routing and activations are excluded from dense counts but included in Actor forward latency. Exact spectral projection runs only after training optimizer updates; deployment retains the ordinary message GEMM with no SVD. Its additional cost belongs to training update throughput and wall time. Every node's individual parameter/FLOP counts are retained in the JSON.

Latency measures eager Actor-only batch-1 deterministic forward, on an already normalized device-resident input, with the same scope and device for all actors. It excludes feature construction, frozen observation normalization, host/device transfers, MuJoCo, and training projection. This is not the CUDA Graph action-collection path. Per-device warmup, repeat counts and hardware are recorded in JSON.

| Actor | Training sample ledger | CPU latency (ms) | GPU latency (ms) |
| --- | --- | ---: | ---: |
| Phase 1 · Monolithic-MLP | Independent 1M actor training interactions | 0.022010 | 0.047592 |
| Phase 1 · Full-Graph-GNN | Independent 1M actor training interactions | 0.041117 | 0.116586 |
| Phase 1 · Thumb-Star | Independent 1M actor training interactions | 0.040129 | 0.114918 |
| Phase 1 · Palm-Hub-Star | Independent 1M actor training interactions | 0.040358 | 0.114185 |
| Run 1 · MST | Independent 1M actor training interactions | 0.041035 | 0.117444 |
| Run 2 · Thumb-Star + KL | Reuse same-seed frozen teacher: 1M teacher + 1M student | 0.041004 | 0.114181 |
| Run 3 · MST + KL | Reuse same-seed frozen teacher: 1M teacher + 1M student | 0.040693 | 0.114349 |
| Run 4 · MST + KL + SN | Reuse same-seed frozen teacher: 1M teacher + 1M student | 0.042820 | 0.114364 |

## Interaction and inherited-information ledger

Only the MST cells inherit the Block graph-selection dependency; the old baselines and Thumb-Star + KL do not retroactively incur graph-design training. Distillation reuses only the completed seed-42 teacher; no fault labels enter training. Reusing the same teacher across ablations does not retrain it.

| Quantity | Environment interactions |
| --- | ---: |
| Completed new student training | 4,000,000 |
| Internal validation/holdout of those runs | 860,000 |
| New frozen B4/B5 evaluation | 1,440,000 |
| **Total new interactions recorded** | **6,300,000** |
| Reused archived frozen outcomes | 1,040,000 |
| Unique existing teacher reused for KL | 1,000,000 |
| Existing Block teachers behind MST selection | 3,000,000 |
| Existing teachers in all T1 Block + Egg calibration | 6,000,000 |

Inherited categories overlap: the KL teacher is one of the Block design teachers, and the Block teachers are part of the T1 total. They are not additional new interactions and must not be summed as independent training runs. T2 training log/manifest hashes retain each run's budget, validation cost and wall time; the diagnostic preflight reused healthy replay and generated no new environment transitions.

Machine-readable outcomes, checkpoint SHA256 values, episode success vectors, source hashes, per-node budgets and Jacobians: [t2_seed42_gate.json](logs/t2_seed42_gate.json).
