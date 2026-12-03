"""Verify a complete Route B matrix, profile its deployed actors and summarize paired seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from run_topology_matrix import protocol, reconcile, write_json

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.models.monolithic import goal_features
from dexcollab.utils.metrics import (
    across_seeds,
    bandwidth_frontier,
    learning_curve_auc,
    paired_contrasts,
    profile_compute,
)


def check_score(row, n):
    scores = row["episode_final_success"]
    if (
        len(scores) != n
        or row["episodes"] != n
        or any(s not in (0, 1) for s in scores)
        or row["successes"] != sum(scores)
        or row["success_rate"] != sum(scores) / n
    ):
        raise ValueError("Evaluation summary disagrees with individual episode outcomes")


def measure(run, matrix, device):
    if not reconcile(run, matrix):
        raise ValueError(f"Missing final artifacts for {run['cell']}")
    records = [json.loads(line) for line in Path(run["log"]).read_text().splitlines()]
    meta, final = records[0], records[-1]
    protocol = matrix["protocol"]
    budget = matrix["steps_per_run"]
    curve = [r for r in records if r["event"] == "validation"]
    expected_steps = list(range(0, budget, protocol["eval_interval"])) + [budget]
    if [r["steps"] for r in curve] != expected_steps:
        raise ValueError(f"Incomplete validation schedule for {run['cell']}")
    for row in curve:
        check_score(row, protocol["eval_episodes"])
    check_score(final, protocol["final_episodes"])
    valid_seeds = {r["first_seed"] for r in curve}
    first_holdout = final["first_seed"]
    holdout_seeds = range(first_holdout, first_holdout + final["episodes"])
    if len(valid_seeds) != 1 or any(
        seed in holdout_seeds
        for seed in range(curve[0]["first_seed"], curve[0]["first_seed"] + curve[0]["episodes"])
    ):
        raise ValueError(f"Inconsistent validation or overlapping holdout seeds for {run['cell']}")
    expected_eval_steps = (sum(r["episodes"] for r in curve) + final["episodes"]) * meta["horizon"]
    if final["eval_steps"] != expected_eval_steps:
        raise ValueError(f"Evaluation interaction accounting disagrees for {run['cell']}")
    if len(records) != len(curve) + 2 or meta["algo"] != protocol["algo"]:
        raise ValueError(f"Unexpected logging events or algorithm settings for {run['cell']}")
    policy, config = load_actor_checkpoint(run["checkpoint"], device)
    model_key = "monolithic_mlp" if run["model"] == "monolithic_mlp" else "graph_policy"
    if config != meta or config["architecture"] != protocol["models"][model_key]:
        raise ValueError(f"Checkpoint and protocol metadata disagree for {run['cell']}")
    with np.load(run["trajectories"]) as replay, torch.inference_mode():
        obs = [
            torch.as_tensor(replay[k][:1, 0], dtype=torch.float32, device=device)
            for k in ("observations", "achieved", "desired")
        ]
        x = policy.actor_state(policy.normalizer(goal_features(*obs)))
        profile = profile_compute(policy.actor, x, hz=meta["hz"])
        device_comparison = {}
        if run["seed"] == matrix["seeds"][0]:
            # Move this exact checkpoint and normalized input only after GPU timing completes.
            cpu = profile_compute(policy.actor.cpu(), x.cpu(), hz=meta["hz"])
            device_comparison["cpu_profile"] = cpu
    return {
        **run,
        "curve": [
            {k: r[k] for k in ("steps", "success_rate", "first_seed", "episodes", "successes")}
            for r in curve
        ],
        "holdout": final,
        "normalized_auc": learning_curve_auc(curve, budget),
        "profile": profile,
        **device_comparison,
        "env_id": meta["env_id"],
    }


def group_runs(runs, seeds):
    groups = {}
    for run in runs:
        key = (run["model"], run["obs_regime"], run["mask_touch"])
        groups.setdefault(key, []).append(run)
    cells = []
    for (model, regime, mask), reps in groups.items():
        reps.sort(key=lambda r: r["seed"])
        if [r["seed"] for r in reps] != sorted(seeds):
            raise ValueError(f"Unexpected training seeds for {model}, {regime}, mask={mask}")
        cell = {"model": model, "obs_regime": regime, "mask_touch": mask, "seeds": sorted(seeds)}
        for metric in ("success_rate", "normalized_auc", "elapsed_s"):
            cell[metric] = across_seeds([r[metric] for r in reps])
        cell["mean_forward_ms"] = across_seeds([r["profile"]["mean_forward_ms"] for r in reps])
        for metric in (
            "communication_scalars",
            "communication_bits",
            "communication_bits_per_s",
            "total_parameters",
            "deterministic_flops",
            "max_node_parameters",
            "max_node_deterministic_flops",
            "device_name",
            "nodes",
        ):
            values = [r["profile"][metric] for r in reps]
            if any(v != values[0] for v in values):
                raise ValueError(f"Inconsistent {metric} in {model}")
            cell[metric] = values[0]
        cells.append(cell)
    return cells


def markdown(result):
    p = result["protocol"]
    cells = result["cells"]
    lines = [
        f"# {result['task']} topology matrix",
        "",
        (
            f"Each policy received {result['steps_per_run']:,} training transitions at "
            f"{p['frequency_hz']} Hz. Each frozen final policy was evaluated on "
            f"{p['final_episodes']} episodes using the official final-step success signal. "
            f"Mean ± sample SD is across training seeds {result['seeds']}. AUC integrates "
            "validation success over training interactions and divides by the full budget."
        ),
        "",
        (
            "| Regime | Touch | Model | Success (%) | AUC | Scalars/step | Bits/step | "
            "Max node / total params | Max node / total dense FLOPs | Latency (ms) |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(m, scale=1, digits=3):
        return f"{m['mean'] * scale:.{digits}f} ± {m['sd'] * scale:.{digits}f}"

    for c in cells:
        lines.append(
            f"| {'S' if c['obs_regime'] == 'shared' else 'H'} | "
            f"{'masked' if c['mask_touch'] else 'native'} | {c['model']} | "
            f"{fmt(c['success_rate'], 100, 1)} | {fmt(c['normalized_auc'])} | "
            f"{c['communication_scalars']} | {c['communication_bits']} | "
            f"{c['max_node_parameters']:,} / {c['total_parameters']:,} | "
            f"{c['max_node_deterministic_flops']:,} / {c['deterministic_flops']:,} | "
            f"{fmt(c['mean_forward_ms'])} |"
        )
    lines.extend(
        [
            "",
            (
                "FLOPs count executed dense operations at two FLOPs per multiply-add, "
                "including padded rows. The JSON includes per-node useful and allocated counts. "
                "Bandwidth charges FP32 messages per directed edge per round. Monolithic input "
                "is centralized, so its inter-agent message count is zero. Latency measures "
                "one normalized observation on the device, after 50 warmups, with a device "
                f"synchronization per forward over 1,000 eager deterministic forwards on {cells[0]['device_name']}."
            ),
            "",
            "## Paired training-seed contrasts",
            "",
            (
                "Positive H1 star-minus-chain values favor the star. Star-minus-full values "
                "quantify the observed cost of the bandwidth reduction. Under H2, a positive "
                "difference of gaps means a larger full-graph advantage after restricting "
                "goal access or masking touch. Three paired seeds support descriptive "
                "comparisons. No equivalence margin was preregistered."
            ),
            "",
            "| Contrast | Success difference (percentage points) | AUC difference |",
            "|---|---:|---:|",
        ]
    )
    for name, c in result["contrasts"].items():
        lines.append(f"| {name} | {fmt(c['success_rate'], 100, 1)} | {fmt(c['normalized_auc'])} |")
    lines.extend(
        [
            "",
            "The measured shared-regime graph bandwidth–mean-success frontier includes "
            + ", ".join(result["shared_pareto"])
            + ".",
            "",
        ]
    )
    pairs = [run for run in result["runs"] if "cpu_profile" in run]
    gpu, cpu = pairs[0]["profile"], pairs[0]["cpu_profile"]
    lines.extend(
        [
            "## Single-observation CPU and GPU timing",
            "",
            (
                f"Each pair uses the same seed-{pairs[0]['seed']} checkpoint and normalized "
                f"FP32 input, with batch size {cpu['forward_batch_size']}, "
                f"{cpu['forward_warmup']} warmups and {cpu['forward_repeats']:,} timed forwards "
                f"on each device. CPU: {cpu['device_name']}. GPU: {gpu['device_name']}. "
                f"PyTorch uses {cpu['torch_cpu_intraop_threads']} intra-op thread(s) and "
                f"{cpu['torch_cpu_interop_threads']} inter-op thread(s). "
                "Throughput counts consecutive single-observation responses per second."
            ),
            "",
            "| Regime | Touch | Model | CPU ms | GPU ms | CPU forwards/s | GPU forwards/s |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for run in pairs:
        gpu, cpu = run["profile"], run["cpu_profile"]
        lines.append(
            f"| {'S' if run['obs_regime'] == 'shared' else 'H'} | "
            f"{'masked' if run['mask_touch'] else 'native'} | {run['model']} | "
            f"{cpu['mean_forward_ms']:.4f} | {gpu['mean_forward_ms']:.4f} | "
            f"{cpu['single_forward_per_s']:.1f} | {gpu['single_forward_per_s']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/logs/b3_matrix.json"))
    parser.add_argument("--output", type=Path, default=Path("results/logs/b3_metrics.json"))
    parser.add_argument("--table", type=Path, default=Path("results/b3_matrix.md"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    matrix = json.loads(args.manifest.read_text())
    expected = protocol(matrix["task"])
    for key in ("seeds", "steps_per_run", "protocol"):
        if matrix[key] != expected[key]:
            raise ValueError(f"Manifest disagrees with configured {key}")
    fields = ("cell", "model", "obs_regime", "mask_touch", "seed")
    if [[r[k] for k in fields] for r in matrix["runs"]] != [
        [r[k] for k in fields] for r in expected["runs"]
    ]:
        raise ValueError("Missing, duplicate or unexpected manifest cells")
    unfinished = [r["cell"] for r in matrix["runs"] if r["status"] != "complete"]
    if unfinished:
        raise SystemExit(f"{len(unfinished)} unfinished runs; first is {unfinished[0]}")
    if torch.device(args.device).type != "cuda":
        raise ValueError("Matrix reporting requires a CUDA primary device for GPU and CPU timings")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    runs = [measure(r, matrix, args.device) for r in matrix["runs"]]
    paired = {}
    for r in runs:
        episode_schedule = (r["curve"][0]["first_seed"], r["holdout"]["first_seed"])
        if paired.setdefault(r["seed"], episode_schedule) != episode_schedule:
            raise ValueError(f"Evaluation seeds differ between conditions for seed {r['seed']}")
    cells = group_runs(runs, matrix["seeds"])
    result = {
        **matrix,
        "runs": runs,
        "cells": cells,
        "contrasts": paired_contrasts(cells),
        "shared_pareto": bandwidth_frontier(cells),
    }
    text = markdown(result)
    write_json(args.output, result)
    args.table.write_text(text)


if __name__ == "__main__":
    main()
