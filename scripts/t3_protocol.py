"""Frozen T3 student/teacher inventory and complete-run validation; no training side effects."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.topology import adjacency_matrix

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
TASK_MODELS = {
    "BlockRotateZ": ("palm_star", "thumb_star", "full_graph"),
    "EggRotate": ("palm_star", "thumb_star"),
}
TASK_PREFIX = {"BlockRotateZ": "block", "EggRotate": "egg"}
MANIFEST = Path("results/logs/t3_training_manifest.json")
THEORY = Path("results/logs/t1_jacobian_topology.json")
SOURCE_MANIFESTS = {
    "BlockRotateZ": Path("results/logs/b3_matrix.json"),
    "EggRotate": Path("results/logs/b4_egg_matrix.json"),
}
REUSED = {
    ("BlockRotateZ", "palm_star", 42): "t2_block_mst_distill_s42",
    ("BlockRotateZ", "thumb_star", 42): "t2_block_thumb_distill_s42",
}
DISTILL_COEF = 0.1
DISTILL_END_STEPS = 500_000
STEPS = 1_000_000
UPDATES = 123_800


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 20):
            result.update(chunk)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def source_hashes():
    """Pin the existing training implementation, its configuration, and this scheduler."""
    paths = [
        Path("scripts/train_shadow.py"),
        Path("scripts/t3_protocol.py"),
        Path("scripts/t3_run_training.py"),
        Path("configs/exp_route_b.yaml"),
        Path("configs/shadow_hand.yaml"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        *sorted(Path("src/dexcollab").rglob("*.py")),
    ]
    return {str(path): digest(path) for path in paths}


def assert_hashes(recorded):
    changed = [path for path, checksum in recorded.items() if digest(path) != checksum]
    if changed:
        raise ValueError(f"Frozen T3 source or artifact changed: {changed}")


def configured_protocol():
    config = yaml.safe_load(Path("configs/exp_route_b.yaml").read_text())
    train, algo, arch = config["training"], config["algo"], config["models"]["graph_policy"]
    if (
        tuple(config["seeds_final"]) != SEEDS
        or train["total_env_steps"] != STEPS
        or algo["name"] != "sac_her"
        or arch["aggregation"] != "mean"
        or arch["message_rounds"] != 1
        or arch["msg_dim"] != 16
        or config["matrix"]["reward"] != "sparse"
        or config["matrix"]["early_stopping"]
    ):
        raise ValueError("Phase 1 fixed-budget SAC+HER configuration has changed")
    return {
        "control_hz": 25,
        "horizon": 100,
        "student_steps": STEPS,
        "updates": UPDATES,
        "reward": "sparse",
        "obs_regime": "shared",
        "mask_touch": False,
        "fault_training_steps": 0,
        "msg_spectral_norm": False,
        "distill_coef": DISTILL_COEF,
        "distill_end_steps": DISTILL_END_STEPS,
        "kl_reduction": "mean over batch and 20 action coordinates; frozen same-seed teacher",
        "num_envs": train["num_envs"],
        "eval_interval": train["eval_interval_steps"],
        "eval_episodes": train["eval_episodes"],
        "final_episodes": train["final_eval_episodes"],
        "batch_size": algo["batch_size"],
        "utd": algo["updates_per_step"],
        "init_alpha": algo["init_alpha"],
        "validation_target": train["validation_target"],
        "architecture": arch,
        "algo": algo,
    }


def verify_mst_topologies():
    theory = read_json(THEORY)
    if tuple(theory["node_order"]) != AGENTS:
        raise ValueError("T1 node order changed")
    selections = {}
    for task in TASK_MODELS:
        edges = theory["tasks"][task]["jacobian_mst"]["edges"]
        links = adjacency_matrix("palm_star", edges=edges)
        if not np.array_equal(links, adjacency_matrix("palm_star")):
            raise ValueError(f"The frozen {task} MST does not equal the requested palm star")
        selections[task] = {
            "edges": edges,
            "named_edges": theory["tasks"][task]["jacobian_mst"]["named_edges"],
            "l2": theory["tasks"][task]["jacobian_mst"]["l2"],
            "inherited_teacher_training_steps": 3_000_000,
        }
    return selections


def teacher_inventory():
    teachers = {}
    for task, path in SOURCE_MANIFESTS.items():
        manifest = read_json(path)
        selected = [
            row
            for row in manifest["runs"]
            if row["model"] == "monolithic_mlp"
            and row["obs_regime"] == "shared"
            and not row["mask_touch"]
            and row["status"] == "complete"
        ]
        if sorted(row["seed"] for row in selected) != list(SEEDS):
            raise ValueError(f"Missing completed Phase 1 teachers for {task}")
        for row in selected:
            checksum = digest(row["checkpoint"])
            if checksum != row["checkpoint_sha256"]:
                raise ValueError("Frozen Phase 1 teacher checkpoint hash changed")
            saved = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
            meta, args = saved["config"], saved["config"]["args"]
            if (
                saved["steps"] != STEPS
                or saved["updates"] != UPDATES
                or args["seed"] != row["seed"]
                or args["task"] != task
                or args["model"] != "monolithic_mlp"
                or args["reward"] != "sparse"
                or args.get("obs_regime", "shared") != "shared"
                or args.get("mask_touch", False)
                or args.get("fault_mode", "none") != "none"
                or meta["hz"] != 25
                or meta["horizon"] != 100
            ):
                raise ValueError("Teacher is not the same-task/seed completed native 25 Hz policy")
            teachers[task, row["seed"]] = {
                "task": task,
                "seed": row["seed"],
                "checkpoint": row["checkpoint"],
                "checkpoint_sha256": checksum,
                "steps": saved["steps"],
                "updates": saved["updates"],
                "source_manifest": str(path),
                "source_manifest_sha256": digest(path),
            }
    return teachers


def expected_args(row, protocol):
    return {
        "model": row["checkpoint_model"],
        "task": row["task"],
        "seed": row["seed"],
        "reward": "sparse",
        "obs_regime": "shared",
        "mask_touch": False,
        "fixed_budget": True,
        "steps": STEPS,
        "msg_spectral_norm": False,
        "teacher_ckpt": row["teacher_checkpoint"],
        "distill_coef": DISTILL_COEF,
        "distill_end_steps": DISTILL_END_STEPS,
        **{
            key: protocol[key]
            for key in (
                "num_envs",
                "eval_interval",
                "eval_episodes",
                "final_episodes",
                "batch_size",
                "utd",
                "init_alpha",
                "validation_target",
            )
        },
    }


def validate_student(row, protocol=None):
    """Validate a completed result and populate actual measurements; return False if unfinished."""
    protocol = configured_protocol() if protocol is None else protocol
    path = Path(row["log"])
    if not path.exists():
        return False
    try:
        records = [json.loads(line) for line in path.read_text().splitlines()]
    except json.JSONDecodeError:
        return False
    if not records or records[-1].get("event") != "holdout":
        return False
    meta, final = records[0], records[-1]
    if meta.get("event") != "config":
        raise ValueError(f"Missing training configuration: {path}")
    args = meta["args"]
    expected = expected_args(row, protocol)
    if any(args.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training arguments differ from the frozen T3 protocol: {path}")
    if (meta["hz"], meta["horizon"]) != (25, 100) or meta["algo"] != protocol["algo"]:
        raise ValueError(f"Physics or SAC+HER optimizer settings changed: {path}")
    arch = dict(meta["architecture"])
    edges = arch.pop("topology_edges", None)
    if arch.pop("msg_spectral_norm", False) or arch != protocol["architecture"]:
        raise ValueError(f"Unexpected architecture or spectral constraint: {path}")
    links = adjacency_matrix(row["checkpoint_model"], edges=edges)
    if not np.array_equal(links, adjacency_matrix(row["model"])):
        raise ValueError("Checkpoint routing differs from its canonical T3 topology")
    if row["model"] == "palm_star" and not np.array_equal(links, adjacency_matrix("palm_star")):
        raise ValueError("MST student routing does not match the frozen palm star")
    bandwidth = int(links.sum()) * protocol["architecture"]["msg_dim"]
    if meta["communication_scalars_per_step"] != bandwidth or bandwidth not in (160, 480):
        raise ValueError("Incorrect one-round FP32 communication budget")
    teacher = meta["distillation"]["teacher"]
    if (
        teacher["checkpoint"] != row["teacher_checkpoint"]
        or teacher["checkpoint_sha256"] != row["teacher_sha256"]
        or teacher["seed"] != row["seed"]
        or teacher["task"] != row["task"]
        or teacher["steps"] != STEPS
        or digest(row["teacher_checkpoint"]) != row["teacher_sha256"]
        or meta["sample_budget"]["fault_training_steps"] != 0
    ):
        raise ValueError("Teacher identity or healthy-training declaration changed")
    if final["steps"] != STEPS or final["updates"] != UPDATES:
        raise ValueError("Student did not complete the exact 1M/123800 budget")
    scores = final["episode_final_success"]
    if (
        final["episodes"] != protocol["final_episodes"]
        or len(scores) != final["episodes"]
        or any(score not in (0, 1) for score in scores)
        or sum(scores) != final["successes"]
        or sum(scores) / len(scores) != final["success_rate"]
    ):
        raise ValueError("Inconsistent frozen training holdout scores")
    pure_sac = [
        r
        for r in records
        if r.get("event") == "validation" and r.get("steps", 0) >= DISTILL_END_STEPS
    ]
    if not pure_sac or pure_sac[-1]["steps"] != STEPS:
        raise ValueError("Missing post-annealing validation records")
    for record in pure_sac:
        metrics = record["metrics"]
        if any(
            metrics[key] != 0 for key in ("distill_kl", "distill_weight", "distill_weighted_kl")
        ):
            raise ValueError("Distillation remained active after 500k student interactions")
        if metrics["actor_loss"] != metrics["sac_actor_loss"]:
            raise ValueError("Post-annealing actor loss differs from pure SAC")
    for record in records:
        if "metrics" in record and not all(np.isfinite(v) for v in record["metrics"].values()):
            raise ValueError("Nonfinite recorded training metric")
    checksum = digest(row["checkpoint"])
    if checksum != final["checkpoint_sha256"]:
        raise ValueError("Checkpoint does not match its final training record")
    if row.get("checkpoint_sha256") and checksum != row["checkpoint_sha256"]:
        raise ValueError("Previously indexed completed checkpoint was replaced")
    saved = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    if saved["steps"] != STEPS or saved["updates"] != UPDATES:
        raise ValueError("Saved checkpoint progress differs from the recorded budget")
    if json.dumps(saved["config"], sort_keys=True) != json.dumps(meta, sort_keys=True):
        raise ValueError("Saved checkpoint metadata differs from the training log")
    if saved["learner"]["num_updates"] != UPDATES:
        raise ValueError("Saved learner update counter differs from the protocol")
    with np.load(row["trajectories"]) as archive:
        if archive["observations"].shape != (16, 101, 153):
            raise ValueError("Unexpected native final training trajectory shape")
        if any(not np.isfinite(archive[key]).all() for key in archive.files):
            raise ValueError("Nonfinite recorded training trajectories")
    trajectory_hash = digest(row["trajectories"])
    if row.get("trajectories_sha256") and trajectory_hash != row["trajectories_sha256"]:
        raise ValueError("Previously indexed trajectory archive changed")
    row.update(
        status="complete",
        checkpoint_sha256=checksum,
        trajectories_sha256=trajectory_hash,
        log_sha256=digest(path),
        steps=final["steps"],
        updates=final["updates"],
        eval_steps=final["eval_steps"],
        elapsed_s=final["elapsed_s"],
        holdout_success=final["success_rate"],
        communication_scalars_per_step=bandwidth,
        actor_parameters=meta["actor_parameters"],
        actor_dense_flops_deterministic=meta["actor_dense_flops_deterministic"],
        post_annealing_validation_points=len(pure_sac),
    )
    return True


def build_training_manifest():
    """Construct the authorized 15-cell inventory, without changing any archived artifact."""
    protocol = configured_protocol()
    teachers = teacher_inventory()
    mst = verify_mst_topologies()
    t2_path = Path("results/logs/t2_training_manifest.json")
    t2_validation = read_json("results/logs/t2_validation.json")
    t2 = read_json(t2_path)
    if not t2["complete"] or not t2_validation["complete"]:
        raise ValueError("T3 requires the accepted complete T2 gate")
    if t2_validation["source_sha256"][str(t2_path)] != digest(t2_path):
        raise ValueError("Accepted T2 training manifest has changed")
    inherited = {row["run_name"]: row for row in t2["runs"]}
    rows = []
    for task, models in TASK_MODELS.items():
        for model in models:
            for seed in SEEDS:
                cell = f"t3_{TASK_PREFIX[task]}_{model}_distill_s{seed}"
                reused_name = REUSED.get((task, model, seed))
                name = reused_name or cell
                teacher = teachers[task, seed]
                row = {
                    "cell_id": cell,
                    "run_name": name,
                    "task": task,
                    "model": model,
                    "checkpoint_model": "jacobian_mst_block"
                    if reused_name == "t2_block_mst_distill_s42"
                    else model,
                    "seed": seed,
                    "source_stage": "T2" if reused_name else "T3",
                    "reused_training": bool(reused_name),
                    "status": "pending",
                    "log": f"results/logs/{name}.jsonl",
                    "checkpoint": f"results/checkpoints/{name}.pt",
                    "trajectories": f"results/checkpoints/{name}.trajectories.npz",
                    "teacher_checkpoint": teacher["checkpoint"],
                    "teacher_sha256": teacher["checkpoint_sha256"],
                    "teacher_training_steps": teacher["steps"],
                    "new_training_steps_planned": 0 if reused_name else STEPS,
                    "inherited_topology_design_steps": 3_000_000 if model == "palm_star" else 0,
                }
                if reused_name:
                    old = inherited[reused_name]
                    for key in ("checkpoint_sha256", "trajectories_sha256"):
                        row[key] = old[key]
                    if not validate_student(row, protocol):
                        raise ValueError("Accepted T2 student is not a completed reusable run")
                rows.append(row)
    sources = {
        str(path): digest(path)
        for path in (
            *SOURCE_MANIFESTS.values(),
            THEORY,
            t2_path,
            Path("results/logs/t2_validation.json"),
            Path("results/logs/t2_seed42_gate.json"),
        )
    }
    return {
        "stage": "T3",
        "schema_version": 1,
        "control_hz": 25,
        "training_seeds": list(SEEDS),
        "task_models": {k: list(v) for k, v in TASK_MODELS.items()},
        "protocol": protocol,
        "source_artifact_sha256": sources,
        "training_source_sha256": source_hashes(),
        "teachers": list(teachers.values()),
        "mst_selections": mst,
        "runs": rows,
        "planned_budget": {
            "student_cells": len(rows),
            "new_student_runs": 13,
            "reused_student_runs": 2,
            "new_student_training_steps": 13_000_000,
            "reused_student_training_steps": 2_000_000,
            "student_training_steps_represented": 15_000_000,
            "unique_reused_teacher_training_steps": 6_000_000,
            "inherited_topology_design_teacher_steps": 6_000_000,
            "accounting": "13M new student interactions plus 2M accepted T2 student interactions. "
            "Six existing 1M same-task/seed teachers are reused, not retrained; they are also "
            "the T1 topology-design teachers, so these inherited costs overlap completely. "
            "Per-cell 1M teacher + 1M student is a provenance charge, not unique new data.",
        },
        "complete": False,
    }
