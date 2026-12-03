# EggRotate topology matrix

Each policy received 1,000,000 training transitions at 25 Hz. Each frozen final policy was evaluated on 100 episodes using the official final-step success signal. Mean ± sample SD is across training seeds [42, 43, 44]. AUC integrates validation success over training interactions and divides by the full budget.

| Regime | Touch | Model | Success (%) | AUC | Scalars/step | Bits/step | Max node / total params | Max node / total dense FLOPs | Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S | native | monolithic_mlp | 93.0 ± 2.6 | 0.528 ± 0.016 | 0 | 0 | 184,104 / 184,104 | 356,352 / 356,352 | 0.050 ± 0.000 |
| S | native | full_graph | 88.7 ± 3.5 | 0.452 ± 0.036 | 480 | 15360 | 14,042 / 84,252 | 27,008 / 162,048 | 0.122 ± 0.001 |
| S | native | palm_star | 81.7 ± 4.2 | 0.413 ± 0.021 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.119 ± 0.002 |
| S | native | thumb_star | 76.7 ± 2.3 | 0.353 ± 0.007 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.118 ± 0.003 |
| S | native | adjacent_chain | 67.0 ± 2.6 | 0.277 ± 0.035 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.119 ± 0.003 |
| S | native | no_comm | 47.0 ± 2.6 | 0.173 ± 0.041 | 0 | 0 | 11,978 / 71,868 | 22,912 / 137,472 | 0.084 ± 0.002 |

FLOPs count executed dense operations at two FLOPs per multiply-add, including padded rows. The JSON includes per-node useful and allocated counts. Bandwidth charges FP32 messages per directed edge per round. Monolithic input is centralized, so its inter-agent message count is zero. Latency measures one normalized observation on the device, after 50 warmups, with a device synchronization per forward over 1,000 eager deterministic forwards on NVIDIA GeForce RTX 5060 Ti.

## Paired training-seed contrasts

Positive H1 star-minus-chain values favor the star. Star-minus-full values quantify the observed cost of the bandwidth reduction. Under H2, a positive difference of gaps means a larger full-graph advantage after restricting goal access or masking touch. Three paired seeds support descriptive comparisons. No equivalence margin was preregistered.

| Contrast | Success difference (percentage points) | AUC difference |
|---|---:|---:|
| H1.palm_star-minus-full_graph | -7.0 ± 1.0 | -0.039 ± 0.054 |
| H1.palm_star-minus-adjacent_chain | 14.7 ± 4.7 | 0.136 ± 0.032 |
| H1.thumb_star-minus-full_graph | -12.0 ± 1.7 | -0.099 ± 0.029 |
| H1.thumb_star-minus-adjacent_chain | 9.7 ± 2.9 | 0.076 ± 0.036 |
| H2.shared-graph-gap | 41.7 ± 2.5 | 0.279 ± 0.040 |

The measured shared-regime graph bandwidth–mean-success frontier includes full_graph, palm_star, no_comm.

## Single-observation CPU and GPU timing

Each pair uses the same seed-42 checkpoint and normalized FP32 input, with batch size 1, 50 warmups and 1,000 timed forwards on each device. CPU: Intel(R) Core(TM) i5-14600K. GPU: NVIDIA GeForce RTX 5060 Ti. PyTorch uses 1 intra-op thread(s) and 1 inter-op thread(s). Throughput counts consecutive single-observation responses per second.

| Regime | Touch | Model | CPU ms | GPU ms | CPU forwards/s | GPU forwards/s |
|---|---|---|---:|---:|---:|---:|
| S | native | monolithic_mlp | 0.0211 | 0.0498 | 47463.2 | 20069.6 |
| S | native | full_graph | 0.0382 | 0.1206 | 26205.8 | 8291.3 |
| S | native | palm_star | 0.0381 | 0.1170 | 26216.9 | 8550.3 |
| S | native | thumb_star | 0.0384 | 0.1152 | 26018.2 | 8684.1 |
| S | native | adjacent_chain | 0.0379 | 0.1153 | 26356.8 | 8675.2 |
| S | native | no_comm | 0.0267 | 0.0823 | 37412.2 | 12147.0 |
