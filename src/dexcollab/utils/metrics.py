"""Budget, response latency and sample-efficiency measurements for Shadow Hand actors."""

import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dexcollab.models.monolithic import MonolithicActor


def _cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def _monolithic_counts(actor):
    layers = [m for m in actor.modules() if isinstance(m, nn.Linear)]
    stochastic = sum(2 * m.in_features * m.out_features for m in layers)
    deterministic = stochastic - 2 * actor.log_std.in_features * actor.log_std.out_features
    parameters = sum(p.numel() for p in actor.parameters())
    node = {
        "parameters": parameters,
        "useful_parameters": parameters,
        "deterministic_flops": deterministic,
        "stochastic_flops": stochastic,
        "useful_deterministic_flops": deterministic,
        "useful_stochastic_flops": stochastic,
    }
    return {
        "nodes": {"monolithic": node},
        "total_parameters": parameters,
        "useful_parameters": parameters,
        "undirected_edges": 0,
        "message_rounds": 0,
        "msg_dim": 0,
        "deterministic_flops": deterministic,
        "stochastic_flops": stochastic,
        "useful_deterministic_flops": deterministic,
        "useful_stochastic_flops": stochastic,
        "communication_scalars": 0,
        "communication_bits": 0,
    }


@torch.inference_mode()
def profile_compute(actor, example, *, hz=25.0, repeats=1000):
    """Single-hand deterministic actor inference on one normalized, device-resident observation.

    Each measurement waits for the result, including Python dispatch + device execution.
    Dense FLOPs count 2 per multiply-add. Elementwise ops and routing are timed but
    excluded from the dense FLOP count. FP32 messages are charged on each directed edge.
    """
    if example.ndim != 2 or example.shape[0] != 1 or repeats < 1 or hz <= 0:
        raise ValueError("Use one observation, a positive repeat count and positive frequency")
    device = next(actor.parameters()).device
    if device != example.device or example.dtype != torch.float32:
        raise ValueError("Use a device-resident FP32 observation on the actor's device")
    counts = (
        _monolithic_counts(actor) if isinstance(actor, MonolithicActor) else actor.compute_counts()
    )
    total = sum(p.numel() for p in actor.parameters())
    if (
        counts["total_parameters"] != total
        or sum(n["parameters"] for n in counts["nodes"].values()) != total
    ):
        raise ValueError("Node parameter counts differ from the stored actor tensors")
    if (
        sum(n["deterministic_flops"] for n in counts["nodes"].values())
        != counts["deterministic_flops"]
    ):
        raise ValueError("Node dense FLOPs do not account for all executed dense operations")
    was_training = actor.training
    warmup = 50
    try:
        actor.eval()
        for _ in range(warmup):
            output = actor(example)
        if not torch.isfinite(output).all().item():
            raise ValueError("Nonfinite actor output")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            actor(example)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    finally:
        actor.train(was_training)
    return {
        **counts,
        "max_node_parameters": max(n["parameters"] for n in counts["nodes"].values()),
        "max_node_deterministic_flops": max(
            n["deterministic_flops"] for n in counts["nodes"].values()
        ),
        "communication_scalars_per_s": hz * counts["communication_scalars"],
        "communication_bits_per_s": hz * counts["communication_bits"],
        "control_hz": hz,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else _cpu_name(),
        "torch_cpu_intraop_threads": torch.get_num_threads(),
        "torch_cpu_interop_threads": torch.get_num_interop_threads(),
        "forward_warmup": warmup,
        "forward_repeats": repeats,
        "forward_batch_size": 1,
        "total_forward_s": elapsed,
        "mean_forward_ms": 1000 * elapsed / repeats,
        "single_forward_per_s": repeats / elapsed,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }


def learning_curve_auc(rows, budget):
    """Trapezoid under logged validation success vs. native interactions, divided by budget."""
    steps = np.asarray([r["steps"] for r in rows], dtype=np.int64)
    rates = np.asarray([r["success_rate"] for r in rows], dtype=np.float64)
    if (
        len(steps) < 2
        or steps[0] != 0
        or steps[-1] != budget
        or np.any(np.diff(steps) <= 0)
        or not np.isfinite(rates).all()
        or np.any((rates < 0) | (rates > 1))
    ):
        raise ValueError(
            "Validation curve must span the entire budget with strictly increasing steps"
        )
    return float(np.sum(np.diff(steps) * (rates[:-1] + rates[1:]) / 2) / budget)


def across_seeds(values):
    """Training seeds are the units of replication, with sample SD when n >= 2."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("Expected finite scalar measurements for a nonempty set of training seeds")
    return {
        "n": len(arr),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None,
        "values": arr.tolist(),
    }


def paired_contrasts(cells):
    """Compute H1 gaps and H2 differences of gaps within each training seed."""
    by_key = {(c["model"], c["obs_regime"], c["mask_touch"]): c for c in cells}
    contrasts = {}

    def add(name, signed_keys):
        ref = by_key[signed_keys[0][1]]
        seeds = ref["seeds"]
        result = {"seeds": seeds}
        for metric in ("success_rate", "normalized_auc"):
            diffs = np.zeros(len(seeds))
            for sign, key in signed_keys:
                entry = by_key[key]
                if entry["seeds"] != seeds:
                    raise ValueError("Differences require identical ordered training seeds")
                diffs += sign * np.asarray(entry[metric]["values"])
            result[metric] = across_seeds(diffs)
        contrasts[name] = result

    def shared(model):
        return (model, "shared", False)

    for star in ("palm_star", "thumb_star"):
        for other in ("full_graph", "adjacent_chain"):
            add(f"H1.{star}-minus-{other}", [(1, shared(star)), (-1, shared(other))])
    healthy_gap = [(1, shared("full_graph")), (-1, shared("no_comm"))]
    add("H2.shared-graph-gap", healthy_gap)
    if ("full_graph", "hub_only", False) in by_key:
        for name, regime, mask in [("hub-only", "hub_only", False), ("masked", "shared", True)]:
            gap = [(1, ("full_graph", regime, mask)), (-1, ("no_comm", regime, mask))]
            add(f"H2.{name}-graph-gap", gap)
            add(f"H2.{name}-minus-shared-gap", gap + [(-s, k) for s, k in healthy_gap])
    return contrasts


def bandwidth_frontier(cells):
    """Empirical nondominated mean success vs directed communication of shared graph actors."""
    points = [
        (c["model"], c["communication_scalars"], c["success_rate"]["mean"])
        for c in cells
        if c["obs_regime"] == "shared" and not c["mask_touch"] and c["model"] != "monolithic_mlp"
    ]
    return [
        model
        for model, cost, score in points
        if not any(
            other_cost <= cost
            and other_score >= score
            and (other_cost < cost or other_score > score)
            for _, other_cost, other_score in points
        )
    ]
