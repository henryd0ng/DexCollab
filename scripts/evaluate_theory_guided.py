"""Evaluate frozen T2 seed-42 ablations on the unchanged paired B4/B5 schedules."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from contextlib import closing
from functools import partial
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np
import torch

from dexcollab.algos.evaluation import evaluate
from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_marl import ShadowHandFault
from dexcollab.envs.shadow_hand_spec import AGENTS, ShadowHandSpec
from dexcollab.envs.vector import vector_env
from dexcollab.models.monolithic import MonolithicActor, goal_features
from dexcollab.utils.metrics import _monolithic_counts, profile_compute
from dexcollab.utils.theory import compute_jacobian_coupling

LOGS = Path("results/logs")
GATE = LOGS / "t2_seed42_gate.json"
SUMMARY = Path("results/summary_t2.md")
STUDENTS = {
    "t2_block_mst_s42": ("jacobian_mst", False, False),
    "t2_block_thumb_distill_s42": ("thumb_star", True, False),
    "t2_block_mst_distill_s42": ("jacobian_mst", True, False),
    "t2_block_mst_distill_specnorm_s42": ("jacobian_mst", True, True),
}
BASELINES = ("monolithic_mlp", "full_graph", "thumb_star", "palm_star")
BASELINE_NAMES = tuple(f"phase1_{model}_s42" for model in BASELINES)
ALL_RUNS = (*BASELINE_NAMES, *STUDENTS)
SIGMAS = (0.5, 1.0, 2.0, 4.0)
MODES = (
    "none",
    *(f"lock_finger:{node}" for node in ("ff", "mf", "rf", "lf")),
    *(f"touch_noise:{node}:{sigma}" for node in AGENTS[:-1] for sigma in SIGMAS),
    *(f"touch_dropout:{node}" for node in AGENTS[:-1]),
)
FIRST_B4 = 240_000_000
FIRST_B5 = 420_000_000
EPISODES = 100
HORIZON = 100
WORKERS = 10


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, document):
    path = Path(path)
    if not path.name.startswith("t2_"):
        raise ValueError("Evaluation logs must use the t2_ prefix")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_sources():
    files = {
        "b3": LOGS / "b3_matrix.json",
        "b4": LOGS / "b4_fault_tolerance.json",
        "b5": LOGS / "b5_reevaluation.json",
        "t1": LOGS / "t1_jacobian_topology.json",
    }
    documents = {key: json.loads(path.read_text()) for key, path in files.items()}
    b4, b5 = documents["b4"], documents["b5"]
    if (
        not b4["complete"]
        or not b5["complete"]
        or b4["protocol"]["first_seed"] != FIRST_B4
        or b5["protocol"]["first_seed"] != FIRST_B5
        or b4["protocol"]["episodes_per_condition"] != EPISODES
        or b5["protocol"]["episodes"] != EPISODES
        or b4["protocol"]["hz"] != 25
        or b4["protocol"]["horizon"] != HORIZON
    ):
        raise ValueError("Archived evaluation protocol differs from Phase 1")
    documents["provenance"] = {
        key: {"path": str(path), "sha256": digest(path)} for key, path in files.items()
    }
    return documents


def state_bank(sources):
    task = sources["t1"]["tasks"]["BlockRotateZ"]
    banks = []
    for source in task["trajectory_sources"]:
        if digest(source["trajectories"]) != source["trajectories_sha256"]:
            raise ValueError("T1 paired healthy trajectory archive changed")
        with np.load(source["trajectories"]) as archive:
            banks.append(tuple(archive[k].copy() for k in ("observations", "achieved", "desired")))
    arrays = tuple(np.concatenate([bank[i] for bank in banks]) for i in range(3))
    if len(arrays[0]) != 48 or task["times"] != [0, 25, 50, 75, 99]:
        raise ValueError("Expected the fixed 48-episode, 240-frame T1 state bank")
    return arrays, task["times"]


def run_definition(name, sources):
    if name in STUDENTS:
        return {
            "run_name": name,
            "phase": "T2",
            "checkpoint": f"results/checkpoints/{name}.pt",
            "expected_model": STUDENTS[name][0],
            "distillation": STUDENTS[name][1],
            "spectral_normalization": STUDENTS[name][2],
        }
    if name not in BASELINE_NAMES:
        raise ValueError(f"Unknown T2 comparison run: {name}")
    model = BASELINES[BASELINE_NAMES.index(name)]
    matches = [
        row
        for row in sources["b3"]["runs"]
        if row["model"] == model
        and row["seed"] == 42
        and row["obs_regime"] == "shared"
        and not row["mask_touch"]
    ]
    if len(matches) != 1 or matches[0]["status"] != "complete":
        raise ValueError("Missing completed Phase 1 reference checkpoint")
    source = matches[0]
    return {
        "run_name": name,
        "phase": "Phase 1",
        "source_run_name": source["run_name"],
        "checkpoint": source["checkpoint"],
        "checkpoint_sha256": source["checkpoint_sha256"],
        "expected_model": model,
        "distillation": False,
        "spectral_normalization": False,
    }


def validate_outcome(row, first_seed):
    values = row["episode_final_success"]
    if (
        row["first_seed"] != first_seed
        or row["episodes"] != EPISODES
        or len(values) != EPISODES
        or any(value not in (0, 1) for value in values)
        or row["successes"] != sum(values)
        or row["success_rate"] != sum(values) / EPISODES
        or not all(
            math.isfinite(row[key])
            for key in ("mean_return", "median_final_rotation_error_rad", "elapsed_s")
        )
        or row["elapsed_s"] <= 0
    ):
        raise ValueError("Invalid or mismatched paired evaluation outcome")


def archived_outcome(sources, definition, panel, mode="none"):
    if definition["phase"] != "Phase 1":
        return None
    archive = "b5" if panel == "healthy_b5" else "b4"
    matches = [
        row
        for row in sources[archive]["runs"]
        if row["checkpoint"] == definition["checkpoint"]
        and (archive == "b5" or row["fault_mode"] == mode)
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Duplicate archived evaluation")
    row = matches[0]
    if row["checkpoint_sha256"] != definition["checkpoint_sha256"]:
        raise ValueError("Archived evaluation checkpoint digest mismatch")
    validate_outcome(row, FIRST_B5 if archive == "b5" else FIRST_B4)
    keys = (
        "first_seed",
        "episodes",
        "successes",
        "success_rate",
        "mean_return",
        "median_final_rotation_error_rad",
        "episode_final_success",
        "elapsed_s",
    )
    return {**{key: row[key] for key in keys}, "source": sources["provenance"][archive]}


def aggregate_faults(conditions):
    """Equal weight per affected finger; denominator is paired B4 healthy success."""
    if set(conditions) != set(MODES):
        raise ValueError("Fault aggregation requires every requested mode")
    groups = {}
    for mode in MODES:
        kind, *parts = mode.split(":")
        group = f"touch_noise:{parts[1]}" if kind == "touch_noise" else kind
        groups.setdefault(group, []).append(mode)
    healthy = conditions["none"]["success_rate"]
    results = {}
    for group, modes in groups.items():
        rates = [conditions[mode]["success_rate"] for mode in modes]
        rate = mean(rates)
        results[group] = {
            "fault_modes": modes,
            "success_rate": rate,
            "retention_ratio": rate / healthy if healthy else None,
            "per_finger_success_rates": rates,
            "per_finger_successes": [conditions[mode]["successes"] for mode in modes],
            "episodes_per_finger": EPISODES,
            "healthy_denominator": healthy,
        }
    return results


def compute_counts(actor):
    counts = (
        _monolithic_counts(actor) if isinstance(actor, MonolithicActor) else actor.compute_counts()
    )
    total = sum(parameter.numel() for parameter in actor.parameters())
    if counts["total_parameters"] != total:
        raise ValueError("Allocated parameter count does not match actor weights")
    return {
        **counts,
        "max_node_parameters": max(node["parameters"] for node in counts["nodes"].values()),
        "max_node_deterministic_flops": max(
            node["deterministic_flops"] for node in counts["nodes"].values()
        ),
        "communication_scalars_per_s": 25 * counts["communication_scalars"],
        "communication_bits_per_s": 25 * counts["communication_bits"],
        "dense_flop_convention": "Two FLOPs per dense multiply-add; routing, activations, "
        "normalization and any spectral-norm computation are excluded from dense FLOPs "
        "and included in measured latency.",
    }


def metadata(definition, meta, checkpoint_sha, sources):
    args = meta["args"]
    model = args["model"]
    expected = definition["expected_model"]
    if expected == "jacobian_mst":
        model_ok = model in ("jacobian_mst", "jacobian_mst_block")
    else:
        model_ok = model == expected
    spectral = meta["architecture"].get("msg_spectral_norm", False)
    coefficient = args.get("distill_coef", 0.0)
    if (
        not model_ok
        or args["seed"] != 42
        or args["task"] != "BlockRotateZ"
        or args.get("obs_regime", "shared") != "shared"
        or args.get("mask_touch", False)
        or args["reward"] != "sparse"
        or meta["hz"] != 25
        or meta["horizon"] != HORIZON
        or spectral != definition["spectral_normalization"]
        or bool(coefficient > 0) != definition["distillation"]
    ):
        raise ValueError(
            f"Checkpoint does not implement the declared ablation: {definition['run_name']}"
        )
    teacher = None
    if definition["distillation"]:
        path = args.get("teacher_ckpt")
        reference = run_definition("phase1_monolithic_mlp_s42", sources)
        if not path or digest(path) != reference["checkpoint_sha256"]:
            raise ValueError("Distillation must reuse the completed same-seed Phase 1 teacher")
        teacher = {
            "checkpoint": str(path),
            "sha256": digest(path),
            "seed": 42,
            "training_steps": 1_000_000,
        }
    return {
        **definition,
        "checkpoint_sha256": checkpoint_sha,
        "model": model,
        "architecture": meta["architecture"],
        "seed": 42,
        "control_hz": 25,
        "teacher": teacher,
        "distill_coef": coefficient,
        "distill_end_steps": args.get("distill_end_steps"),
        "sample_ledger": {
            "actor_training_steps": 1_000_000,
            "new_student_steps": 1_000_000 if definition["phase"] == "T2" else 0,
            "reused_frozen_teacher_steps": 1_000_000 if teacher else 0,
            "teacher_plus_student_steps": 2_000_000 if teacher else 1_000_000,
            "label": "Reuse same-seed frozen teacher: 1M teacher + 1M student"
            if teacher
            else "Independent 1M actor training interactions",
            "topology_selection": "Fixed T1 graph from three Phase 1 healthy teachers; "
            "3M existing Block teacher interactions, shared across comparisons; "
            "no new selection interactions and no evaluation labels used",
        },
    }


def evaluation_protocol(sources):
    return {
        "task": "BlockRotateZ",
        "seed": 42,
        "horizon": HORIZON,
        "control_hz": 25,
        "device": "cpu",
        "torch_threads": 1,
        "num_envs": WORKERS,
        "healthy_b5": {"first_seed": FIRST_B5, "episodes": EPISODES},
        "fault_b4": {
            "first_seed": FIRST_B4,
            "episodes_per_mode": EPISODES,
            "fault_modes": list(MODES),
        },
        "success": "Official is_success at final step100; frozen deterministic tanh(mean)",
        "retention": "Fault absolute success / same-checkpoint B4 paired healthy success",
        "fault_aggregation": "Equal weight over four non-thumb locks or five tactile fingers",
        "noise": "Native touch units before frozen normalization; original ShadowHandFault "
        "reset-seed child RNG paired across models and sigma; sigma4 extends B4 unchanged",
        "sources": sources["provenance"],
    }


def evaluate_run(name, sources, bank, times, *, skip_profile=False, profile_devices=("cpu",)):
    definition = run_definition(name, sources)
    checkpoint = Path(definition["checkpoint"])
    actual_sha = digest(checkpoint)
    if definition.get("checkpoint_sha256", actual_sha) != actual_sha:
        raise ValueError("Phase 1 checkpoint changed")
    policy, meta = load_actor_checkpoint(checkpoint, expected_progress=(1_000_000, 123800))
    details = metadata(definition, meta, actual_sha, sources)
    protocol = evaluation_protocol(sources)
    path = LOGS / f"t2_eval_{name}.json"
    doc = {"protocol": protocol, "metadata": details, "fault_conditions": {}, "complete": False}
    if path.exists():
        doc = json.loads(path.read_text())
        if doc["protocol"] != protocol or doc["metadata"] != details:
            raise ValueError(f"Stored evaluation protocol/checkpoint changed: {path}")
    if "healthy_b5" in doc:
        validate_outcome(doc["healthy_b5"], FIRST_B5)
    for mode, row in doc["fault_conditions"].items():
        if mode not in MODES:
            raise ValueError("Unexpected saved fault mode")
        validate_outcome(row, FIRST_B4)
    for panel, mode in (("healthy_b5", "none"), *(("fault_b4", mode) for mode in MODES)):
        target = doc if panel == "healthy_b5" else doc["fault_conditions"]
        key = panel if panel == "healthy_b5" else mode
        if key not in target:
            previous = archived_outcome(sources, details, panel, mode)
            if previous is not None:
                target[key] = previous
    spec = ShadowHandSpec.load()
    env_id = spec.env_ids["BlockRotateZ"]["sparse"]
    with gym.make(env_id) as native:
        native.reset(seed=FIRST_B4)
        spec.verify_live(native)
        if native.unwrapped.dt != 0.04 or native.spec.max_episode_steps != HORIZON:
            raise ValueError("Official Shadow Hand control frequency/horizon changed")
    pending = [("healthy_b5", "none")] if "healthy_b5" not in doc else []
    pending += [("fault_b4", mode) for mode in MODES if mode not in doc["fault_conditions"]]
    if pending:
        wrapper = partial(ShadowHandFault, hand_spec=spec, evaluation=True)
        with closing(vector_env(env_id, WORKERS, wrapper=wrapper)) as env:
            for panel, mode in pending:
                env.call("set_fault_mode", mode)
                first_seed = FIRST_B5 if panel == "healthy_b5" else FIRST_B4
                started = time.monotonic()
                row = {
                    **evaluate(env, policy, HORIZON, EPISODES, first_seed),
                    "elapsed_s": time.monotonic() - started,
                    "source": "new_t2_frozen_evaluation",
                }
                validate_outcome(row, first_seed)
                if panel == "healthy_b5":
                    doc[panel] = row
                else:
                    doc["fault_conditions"][mode] = row
                save(path, doc)
                print(f"{name} {panel}/{mode}: {row['successes']}/{EPISODES}", flush=True)
    doc["fault_aggregate"] = aggregate_faults(doc["fault_conditions"])
    if "jacobian" not in doc:
        doc["jacobian"] = compute_jacobian_coupling(policy, spec, *bank, times=times)
    doc["jacobian"]["mean_off_source_private_norm"] = mean(
        doc["jacobian"]["other_nodes_mean_frobenius"]
    )
    doc["jacobian"]["rms_off_source_private_norm"] = float(
        np.sqrt(np.mean(np.square(doc["jacobian"]["other_nodes_rms_frobenius"])))
    )
    doc["compute"] = compute_counts(policy.actor)
    if definition["phase"] == "T2" and (
        doc["compute"]["undirected_edges"] != 5 or doc["compute"]["communication_scalars"] != 160
    ):
        raise ValueError("T2 students must retain exactly five edges and 160 scalars/step")
    if not skip_profile:
        doc.setdefault("profiles", {})
        for device in profile_devices:
            if device in doc["profiles"]:
                continue
            profiled, _ = load_actor_checkpoint(checkpoint, device=device)
            raw = tuple(torch.as_tensor(x[0, :1], device=device).float() for x in bank)
            example = profiled.actor_state(profiled.normalizer(goal_features(*raw)))
            doc["profiles"][device] = profile_compute(profiled.actor, example, repeats=300)
    rows = [doc["healthy_b5"], *doc["fault_conditions"].values()]
    doc["new_evaluation_steps"] = HORIZON * sum(
        row["episodes"] for row in rows if row["source"] == "new_t2_frozen_evaluation"
    )
    doc["reused_evaluation_steps"] = HORIZON * sum(
        row["episodes"] for row in rows if row["source"] != "new_t2_frozen_evaluation"
    )
    doc["complete"] = True
    save(path, doc)
    return doc


def percent(value):
    return "undefined" if value is None else f"{100 * value:.2f}"


def render_summary(gate):
    labels = {
        "phase1_monolithic_mlp_s42": "Phase 1 · Monolithic-MLP",
        "phase1_full_graph_s42": "Phase 1 · Full-Graph-GNN",
        "phase1_thumb_star_s42": "Phase 1 · Thumb-Star",
        "phase1_palm_star_s42": "Phase 1 · Palm-Hub-Star",
        "t2_block_mst_s42": "Run 1 · MST",
        "t2_block_thumb_distill_s42": "Run 2 · Thumb-Star + KL",
        "t2_block_mst_distill_s42": "Run 3 · MST + KL",
        "t2_block_mst_distill_specnorm_s42": "Run 4 · MST + KL + SN",
    }
    topology_labels = {
        "full_graph": "Full-Graph-GNN",
        "palm_star": "Palm-Hub-Star",
        "thumb_star": "Thumb-Star",
        "adjacent_chain": "Adjacent-Chain",
        "no_comm": "No-Comm",
    }
    lines = [
        "# T2 seed-42 theory-guided frozen evaluation",
        "",
        (
            f"Status: {'complete' if gate['complete'] else 'in progress'}; "
            f"{len(gate['runs'])}/{len(ALL_RUNS)} comparison actors complete. "
            "Official 25 Hz, 100-step episodes, shared object/goal and native touch."
        ),
        "",
        "## T1 calibration and graph selection",
        "",
        (
            "The primary coupling is RMS Frobenius, so its square is mean Jacobian energy. "
            "The L2 cut sums squared missing directed blocks; L1 sums their RMS magnitudes. "
            "B5 success averages the three Phase 1 seeds and was not used to choose the graph."
        ),
        "",
        "| Task | Topology | L2 cut energy | L1 cut | B5 success (%) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for task_name, task in gate["theory_calibration"]["tasks"].items():
        for cut in task["phase1_topologies"]:
            lines.append(
                f"| {task_name} | {topology_labels[cut['topology']]} | "
                f"{cut['l2']:.6f} | {cut['l1']:.6f} | "
                f"{percent(cut['b5_success_mean'])} |"
            )
        tree = task["jacobian_mst"]
        lines.append(f"| {task_name} | Derived MST | {tree['l2']:.6f} | {tree['l1']:.6f} | — |")
    lines += [
        "",
        (
            "| Task | Primary ρ (L2 vs success) | Primary ρ (L1 vs success) | "
            "Historical own-replay mean-norm ρ |"
        ),
        "| --- | ---: | ---: | ---: |",
    ]
    for task_name, task in gate["theory_calibration"]["tasks"].items():
        old = task["aggregation_sensitivity_not_used_for_selection"][
            "own_training_states_mean_norm"
        ]
        lines.append(
            f"| {task_name} | {task['spearman']['l2']['rho_cut_vs_success']:.3f} | "
            f"{task['spearman']['l1']['rho_cut_vs_success']:.3f} | "
            f"{old['rho_cut_l2_vs_success']:.3f} |"
        )
    lines += [
        "",
        (
            "Historical own-replay mean-norm sensitivity is a separately reported "
            "estimator, not the primary energy estimator or T2 graph selector. These "
            "five-topology correlations are descriptive and do not establish a universal "
            "success ordering or causal law."
        ),
        "",
    ]
    for task_name, task in gate["theory_calibration"]["tasks"].items():
        edges = task["jacobian_mst"]["named_edges"]
        palm = all("palm_wrist" in edge for edge in edges)
        suffix = " (= Palm-Hub-Star)" if palm else ""
        lines.append(
            f"{task_name} MST{suffix}: "
            + ", ".join(f"{first}–{second}" for first, second in edges)
            + "."
        )
    lines += [
        "",
        (
            "The Block RMS tree is an existing Phase 1 topology. Run 1 therefore retests "
            "that topology; it cannot demonstrate a gain from a novel graph. Full T1 matrices, "
            "seed-level cuts and sensitivity analyses are in "
            "[t1_jacobian_topology.json](logs/t1_jacobian_topology.json)."
        ),
        "",
        "## Paired frozen outcomes",
        "",
        (
            "B5 healthy uses reset seeds 420000000–420000099. All fault columns and their "
            "healthy denominators use paired B4 seeds 240000000–240000099. Cells show absolute "
            "success / retention (%). Locks average four non-thumb fingers; noise and dropout "
            "average five fingers. The seed-42 comparison is descriptive, not a multi-seed claim."
        ),
        "",
        "| Actor | Healthy B5 | Healthy B4 | Lock | Noise 0.5 | Noise 1 | Noise 2 | Noise 4 | Dropout |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = ("lock_finger", *(f"touch_noise:{sigma}" for sigma in SIGMAS), "touch_dropout")
    for row in gate["runs"]:
        aggregates = row["fault_aggregate"]
        cells = [
            labels[row["metadata"]["run_name"]],
            percent(row["healthy_b5"]["success_rate"]),
            percent(aggregates["none"]["success_rate"]),
        ]
        cells += [
            f"{percent(aggregates[g]['success_rate'])} / "
            f"{percent(aggregates[g]['retention_ratio'])}"
            for g in groups
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if gate["comparisons"]:
        lines += [
            "",
            (
                "Differences below are absolute-success percentage points "
                "(actor minus reference), computed on the same episode schedule. "
                "Positive favors the actor. Single-seed differences are descriptive."
            ),
            "",
            "| Actor | Reference | Healthy B5 Δ | Lock Δ | Noise 4 Δ | Dropout Δ |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for comparison in gate["comparisons"]:
            deltas = comparison["absolute_success_delta_percentage_points"]
            values = " | ".join(
                f"{deltas[key]:+.2f}"
                for key in ("healthy_b5", "lock_finger", "touch_noise:4.0", "touch_dropout")
            )
            lines.append(
                f"| {labels[comparison['actor']]} | {labels[comparison['reference']]} | {values} |"
            )
    lines += [
        "",
        "## Sensitivity, deployment budgets and latency",
        "",
        (
            "All Jacobians use the same 240 healthy states from the T1 48-episode "
            "training bank. Units are deterministic post-tanh action per frozen actor "
            "training SD before input clipping. Off-source means first stack all other "
            "recipient blocks for each source, take the norm per state, then average "
            "states and the six sources. RMS is reported separately. Full 6×6 private "
            "and tactile mean/RMS matrices are in the JSON log."
        ),
        "",
        (
            "| Actor | Mean off-source norm | RMS off-source norm | Scalars/step | "
            "Total actor parameters | Max-node parameters | Max-node dense FLOPs |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in gate["runs"]:
        c, jac = row["compute"], row["jacobian"]
        lines.append(
            f"| {labels[row['metadata']['run_name']]} | "
            f"{jac['mean_off_source_private_norm']:.6f} | "
            f"{jac['rms_off_source_private_norm']:.6f} | "
            f"{c['communication_scalars']} | {c['total_parameters']} | "
            f"{c['max_node_parameters']} | {c['max_node_deterministic_flops']} |"
        )
    lines += [
        "",
        (
            "Dense FLOPs count two per matrix multiply-add. Routing and activations are "
            "excluded from dense counts but included in Actor forward latency. Exact "
            "spectral projection runs only after training optimizer updates; deployment "
            "retains the ordinary message GEMM with no SVD. Its additional cost belongs "
            "to training update throughput and wall time. Every node's individual "
            "parameter/FLOP counts are retained in the JSON."
        ),
        "",
        (
            "Latency measures eager Actor-only batch-1 deterministic forward, on an already "
            "normalized device-resident input, with the same scope and device for all actors. "
            "It excludes feature construction, frozen observation normalization, host/device "
            "transfers, MuJoCo, and training projection. This is not the CUDA Graph action-collection "
            "path. Per-device warmup, repeat counts and hardware are recorded in JSON."
        ),
        "",
        "| Actor | Training sample ledger | CPU latency (ms) | GPU latency (ms) |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in gate["runs"]:
        timings = [
            f"{row['profiles'][dev]['mean_forward_ms']:.6f}"
            if dev in row.get("profiles", {})
            else "pending"
            for dev in ("cpu", "cuda")
        ]
        lines.append(
            f"| {labels[row['metadata']['run_name']]} | "
            f"{row['metadata']['sample_ledger']['label']} | {' | '.join(timings)} |"
        )
    lines += [
        "",
        "## Interaction and inherited-information ledger",
        "",
        (
            "Only the MST cells inherit the Block graph-selection dependency; the old "
            "baselines and Thumb-Star + KL do not retroactively incur graph-design training. "
            "Distillation reuses only the completed seed-42 teacher; no fault labels "
            "enter training. Reusing the same teacher across ablations does not retrain it."
        ),
        "",
    ]
    ledger = gate["interaction_ledger"]
    lines += [
        "| Quantity | Environment interactions |",
        "| --- | ---: |",
        f"| Completed new student training | {ledger['new_student_training_steps']:,} |",
        f"| Internal validation/holdout of those runs | {ledger['new_internal_evaluation_steps']:,} |",
        f"| New frozen B4/B5 evaluation | {ledger['new_frozen_evaluation_steps']:,} |",
        f"| **Total new interactions recorded** | **{ledger['new_environment_interactions_total']:,}** |",
        f"| Reused archived frozen outcomes | {ledger['reused_frozen_evaluation_steps']:,} |",
        f"| Unique existing teacher reused for KL | {ledger['reused_kl_teacher_steps_unique']:,} |",
        f"| Existing Block teachers behind MST selection | {ledger['inherited_block_graph_design_steps']:,} |",
        f"| Existing teachers in all T1 Block + Egg calibration | {ledger['inherited_t1_both_task_teacher_steps']:,} |",
        "",
        (
            "Inherited categories overlap: the KL teacher is one of the Block "
            "design teachers, and the Block teachers are part of the T1 total. They "
            "are not additional new interactions and must not be summed as independent "
            "training runs. T2 training log/manifest hashes retain each run's budget, "
            "validation cost and wall time; the diagnostic preflight reused healthy "
            "replay and generated no new environment transitions."
        ),
        "",
    ]
    if not ledger["training_manifest_complete"]:
        lines += [
            (
                "The training manifest is still in progress; its recorded completed-run "
                "totals omit unfinished training work until the next summary refresh."
            ),
            "",
        ]
    lines += [
        (
            "Machine-readable outcomes, checkpoint SHA256 values, episode success vectors, "
            "source hashes, per-node budgets and Jacobians: "
            "[t2_seed42_gate.json](logs/t2_seed42_gate.json)."
        ),
        "",
    ]
    return "\n".join(lines)


def summarize(sources):
    rows = []
    protocol = evaluation_protocol(sources)
    for name in ALL_RUNS:
        path = LOGS / f"t2_eval_{name}.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if row["protocol"] != protocol:
            raise ValueError("Cannot summarize incompatible evaluation protocols")
        if row["metadata"]["checkpoint_sha256"] != digest(row["metadata"]["checkpoint"]):
            raise ValueError("Evaluated checkpoint has changed")
        if row["complete"]:
            validate_outcome(row["healthy_b5"], FIRST_B5)
            for outcome in row["fault_conditions"].values():
                validate_outcome(outcome, FIRST_B4)
            if row["fault_aggregate"] != aggregate_faults(row["fault_conditions"]):
                raise ValueError("Stored fault aggregate is inconsistent")
            rows.append(row)
    gate = {
        "protocol": protocol,
        "required_runs": list(ALL_RUNS),
        "complete": len(rows) == len(ALL_RUNS),
        "runs": rows,
        "missing_runs": [
            name for name in ALL_RUNS if name not in {row["metadata"]["run_name"] for row in rows}
        ],
        "new_evaluation_steps": sum(row["new_evaluation_steps"] for row in rows),
        "reused_evaluation_steps": sum(row["reused_evaluation_steps"] for row in rows),
    }
    gate["theory_calibration"] = {
        "source": sources["provenance"]["t1"],
        "tasks": {
            name: {
                key: task[key]
                for key in (
                    "phase1_topologies",
                    "spearman",
                    "jacobian_mst",
                    "coupling_matrix_rms",
                    "aggregation_sensitivity_not_used_for_selection",
                )
            }
            for name, task in sources["t1"]["tasks"].items()
        },
    }
    training_path = LOGS / "t2_training_manifest.json"
    training = json.loads(training_path.read_text()) if training_path.exists() else None
    recorded = [row for row in training["runs"] if "steps" in row] if training else []
    if any(row["run_name"] not in STUDENTS for row in recorded):
        raise ValueError("Unexpected training run in T2 reporting ledger")
    new_training = sum(row["steps"] for row in recorded)
    new_internal_eval = sum(row["eval_steps"] for row in recorded)
    kl_teachers = {
        row["metadata"]["teacher"]["sha256"]: row["metadata"]["teacher"]["training_steps"]
        for row in rows
        if row["metadata"]["teacher"] is not None
    }
    gate["interaction_ledger"] = {
        "training_manifest": {"path": str(training_path), "sha256": digest(training_path)}
        if training
        else None,
        "training_manifest_complete": bool(training and training["complete"]),
        "completed_training_runs": len(recorded),
        "new_student_training_steps": new_training,
        "new_internal_evaluation_steps": new_internal_eval,
        "new_frozen_evaluation_steps": gate["new_evaluation_steps"],
        "new_environment_interactions_total": new_training
        + new_internal_eval
        + gate["new_evaluation_steps"],
        "reused_frozen_evaluation_steps": gate["reused_evaluation_steps"],
        "reused_kl_teacher_steps_unique": sum(kl_teachers.values()),
        "inherited_block_graph_design_steps": sources["b3"]["steps_per_run"]
        * len(sources["t1"]["tasks"]["BlockRotateZ"]["teachers"]),
        "inherited_t1_both_task_teacher_steps": sources["t1"]["inherited_teacher_training_steps"],
        "training_gradient_updates": sum(row["updates"] for row in recorded),
        "training_wall_seconds_including_internal_evaluation": sum(
            row["elapsed_s"] for row in recorded
        ),
        "design_dependency_by_run": {
            name: (
                "T1 Block RMS-derived graph"
                if name in STUDENTS and STUDENTS[name][0] == "jacobian_mst"
                else "No T1 graph-design dependency"
            )
            for name in ALL_RUNS
        },
        "accounting_note": "Existing KL teacher steps are a subset of existing Block design "
        "steps, which are a subset of T1 both-task teacher steps; inherited categories overlap. "
        "Per-run metadata preserves the original evaluation receipt. This ledger identifies "
        "actual design dependencies without charging existing baselines for later graph design.",
    }
    gate["comparisons"] = []
    if gate["complete"]:
        indexed = {row["metadata"]["run_name"]: row for row in rows}
        pairs = [(student, reference) for student in STUDENTS for reference in BASELINE_NAMES]
        pairs.append(("t2_block_mst_distill_specnorm_s42", "t2_block_mst_distill_s42"))
        for actor_name, reference_name in pairs:
            actor, reference = indexed[actor_name], indexed[reference_name]
            deltas = {
                "healthy_b5": 100
                * (actor["healthy_b5"]["success_rate"] - reference["healthy_b5"]["success_rate"])
            }
            for mode in ("lock_finger", "touch_noise:4.0", "touch_dropout"):
                deltas[mode] = 100 * (
                    actor["fault_aggregate"][mode]["success_rate"]
                    - reference["fault_aggregate"][mode]["success_rate"]
                )
            gate["comparisons"].append(
                {
                    "actor": actor_name,
                    "reference": reference_name,
                    "absolute_success_delta_percentage_points": deltas,
                    "interpretation": "Descriptive within-training-seed comparison on paired "
                    "episodes; positive favors actor. No multi-seed uncertainty claim.",
                }
            )
    gate["reporting_clarifications"] = {
        "spectral_projection": "Exact per-node SVD projection occurs only after training "
        "optimizer steps; frozen deployment uses the ordinary message GEMM. Projection "
        "cost is included in training throughput/wall time, not actor inference latency.",
        "latency_scope": "Eager deterministic batch-1 Actor forward on normalized device-"
        "resident input; excludes observation preprocessing/normalization, transfers, "
        "MuJoCo, action CUDA Graph capture/replay, and training-only projection.",
        "dense_flops": "Two FLOPs per matrix multiply-add; in-actor routing and activations "
        "are excluded from dense FLOPs but included in forward timing. This scope supersedes "
        "the generic dense_flop_convention string in the preserved per-run receipts.",
    }
    save(GATE, gate)
    SUMMARY.write_text(render_summary(gate))
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-name", choices=ALL_RUNS)
    selection.add_argument("--baselines", action="store_true")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--profile-device", choices=("cpu", "cuda", "both"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = read_sources()
    LOGS.mkdir(parents=True, exist_ok=True)
    with GATE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.summarize_only:
            names = ALL_RUNS if args.all else BASELINE_NAMES if args.baselines else (args.run_name,)
            bank, times = state_bank(sources)
            devices = ("cpu", "cuda") if args.profile_device == "both" else (args.profile_device,)
            for name in names:
                evaluate_run(
                    name,
                    sources,
                    bank,
                    times,
                    skip_profile=args.skip_profile,
                    profile_devices=devices,
                )
                summarize(sources)
        gate = summarize(sources)
        print(
            f"T2 evaluation: {len(gate['runs'])}/{len(ALL_RUNS)} actors complete; "
            f"gate complete={gate['complete']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
