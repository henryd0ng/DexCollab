# BlockRotateZ topology matrix

Each policy received 1,000,000 training transitions at 25 Hz. Each frozen final policy was evaluated on 100 episodes using the official final-step success signal. Mean ± sample SD is across training seeds [42, 43, 44]. AUC integrates validation success over training interactions and divides by the full budget.

| Regime | Touch | Model | Success (%) | AUC | Scalars/step | Bits/step | Max node / total params | Max node / total dense FLOPs | Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S | native | monolithic_mlp | 89.0 ± 6.1 | 0.671 ± 0.025 | 0 | 0 | 184,104 / 184,104 | 356,352 / 356,352 | 0.050 ± 0.001 |
| S | native | full_graph | 80.0 ± 1.0 | 0.584 ± 0.042 | 480 | 15360 | 14,042 / 84,252 | 27,008 / 162,048 | 0.123 ± 0.001 |
| S | native | palm_star | 73.0 ± 8.2 | 0.555 ± 0.022 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.121 ± 0.002 |
| S | native | thumb_star | 75.0 ± 3.6 | 0.556 ± 0.039 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.120 ± 0.000 |
| S | native | adjacent_chain | 62.7 ± 9.3 | 0.499 ± 0.037 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.120 ± 0.001 |
| S | native | no_comm | 59.7 ± 7.2 | 0.473 ± 0.073 | 0 | 0 | 11,978 / 71,868 | 22,912 / 137,472 | 0.084 ± 0.000 |
| H | native | full_graph | 79.3 ± 5.1 | 0.572 ± 0.054 | 480 | 15360 | 13,018 / 78,108 | 24,960 / 149,760 | 0.121 ± 0.001 |
| H | native | palm_star | 74.7 ± 10.5 | 0.550 ± 0.016 | 160 | 5120 | 13,018 / 78,108 | 24,960 / 149,760 | 0.121 ± 0.001 |
| H | native | thumb_star | 72.0 ± 14.1 | 0.442 ± 0.063 | 160 | 5120 | 13,018 / 78,108 | 24,960 / 149,760 | 0.120 ± 0.001 |
| H | native | adjacent_chain | 74.0 ± 20.8 | 0.492 ± 0.078 | 160 | 5120 | 13,018 / 78,108 | 24,960 / 149,760 | 0.120 ± 0.001 |
| H | native | no_comm | 21.0 ± 4.4 | 0.168 ± 0.036 | 0 | 0 | 10,954 / 65,724 | 20,864 / 125,184 | 0.084 ± 0.001 |
| S | masked | monolithic_mlp | 84.3 ± 5.1 | 0.610 ± 0.040 | 0 | 0 | 184,104 / 184,104 | 356,352 / 356,352 | 0.050 ± 0.000 |
| S | masked | full_graph | 70.7 ± 9.0 | 0.515 ± 0.043 | 480 | 15360 | 14,042 / 84,252 | 27,008 / 162,048 | 0.122 ± 0.000 |
| S | masked | palm_star | 60.7 ± 7.6 | 0.474 ± 0.071 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.121 ± 0.001 |
| S | masked | thumb_star | 73.3 ± 2.3 | 0.495 ± 0.043 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.121 ± 0.002 |
| S | masked | adjacent_chain | 58.3 ± 3.5 | 0.430 ± 0.053 | 160 | 5120 | 14,042 / 84,252 | 27,008 / 162,048 | 0.121 ± 0.001 |
| S | masked | no_comm | 57.7 ± 7.8 | 0.402 ± 0.020 | 0 | 0 | 11,978 / 71,868 | 22,912 / 137,472 | 0.085 ± 0.001 |

FLOPs count executed dense operations at two FLOPs per multiply-add, including padded rows. The JSON includes per-node useful and allocated counts. Bandwidth charges FP32 messages per directed edge per round. Monolithic input is centralized, so its inter-agent message count is zero. Latency measures one normalized observation on the device, after 50 warmups, with a device synchronization per forward over 1,000 eager deterministic forwards on NVIDIA GeForce RTX 5060 Ti.

## Paired training-seed contrasts

Positive H1 star-minus-chain values favor the star. Star-minus-full values quantify the observed cost of the bandwidth reduction. Under H2, a positive difference of gaps means a larger full-graph advantage after restricting goal access or masking touch. Three paired seeds support descriptive comparisons. No equivalence margin was preregistered.

| Contrast | Success difference (percentage points) | AUC difference |
|---|---:|---:|
| H1.palm_star-minus-full_graph | -7.0 ± 9.2 | -0.028 ± 0.020 |
| H1.palm_star-minus-adjacent_chain | 10.3 ± 5.1 | 0.057 ± 0.027 |
| H1.thumb_star-minus-full_graph | -5.0 ± 4.4 | -0.028 ± 0.009 |
| H1.thumb_star-minus-adjacent_chain | 12.3 ± 10.1 | 0.057 ± 0.042 |
| H2.shared-graph-gap | 20.3 ± 7.2 | 0.111 ± 0.032 |
| H2.hub-only-graph-gap | 58.3 ± 1.2 | 0.404 ± 0.040 |
| H2.hub-only-minus-shared-gap | 38.0 ± 6.1 | 0.294 ± 0.049 |
| H2.masked-graph-gap | 13.0 ± 3.0 | 0.113 ± 0.023 |
| H2.masked-minus-shared-gap | -7.3 ± 8.0 | 0.002 ± 0.054 |

The measured shared-regime graph bandwidth–mean-success frontier includes full_graph, thumb_star, no_comm.

## Single-observation CPU and GPU timing

Each pair uses the same seed-42 checkpoint and normalized FP32 input, with batch size 1, 50 warmups and 1,000 timed forwards on each device. CPU: Intel(R) Core(TM) i5-14600K. GPU: NVIDIA GeForce RTX 5060 Ti. PyTorch uses 1 intra-op thread(s) and 1 inter-op thread(s). Throughput counts consecutive single-observation responses per second.

| Regime | Touch | Model | CPU ms | GPU ms | CPU forwards/s | GPU forwards/s |
|---|---|---|---:|---:|---:|---:|
| S | native | monolithic_mlp | 0.0217 | 0.0499 | 46071.1 | 20044.0 |
| S | native | full_graph | 0.0398 | 0.1212 | 25134.2 | 8252.2 |
| S | native | palm_star | 0.0390 | 0.1181 | 25667.7 | 8464.2 |
| S | native | thumb_star | 0.0397 | 0.1199 | 25208.2 | 8340.3 |
| S | native | adjacent_chain | 0.0394 | 0.1194 | 25394.0 | 8373.0 |
| S | native | no_comm | 0.0275 | 0.0833 | 36406.4 | 12009.2 |
| H | native | full_graph | 0.0391 | 0.1220 | 25586.9 | 8199.7 |
| H | native | palm_star | 0.0393 | 0.1214 | 25428.8 | 8240.4 |
| H | native | thumb_star | 0.0390 | 0.1203 | 25644.7 | 8312.0 |
| H | native | adjacent_chain | 0.0387 | 0.1197 | 25824.6 | 8355.3 |
| H | native | no_comm | 0.0277 | 0.0838 | 36115.9 | 11939.7 |
| S | masked | monolithic_mlp | 0.0219 | 0.0495 | 45642.8 | 20219.5 |
| S | masked | full_graph | 0.0396 | 0.1227 | 25247.1 | 8152.2 |
| S | masked | palm_star | 0.0394 | 0.1227 | 25386.4 | 8151.0 |
| S | masked | thumb_star | 0.0395 | 0.1226 | 25291.2 | 8155.6 |
| S | masked | adjacent_chain | 0.0394 | 0.1227 | 25384.2 | 8146.9 |
| S | masked | no_comm | 0.0278 | 0.0859 | 35908.5 | 11644.6 |
