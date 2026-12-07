"""Verify completed T2 evidence, frozen actors and budgets without new training or rollouts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np
import torch
from check_phase1_compatibility import verify_fingerprints

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.topology import adjacency_matrix

LOGS = Path("results/logs")
TRAINING = LOGS / "t2_training_manifest.json"
GATE = LOGS / "t2_seed42_gate.json"
TEACHER = "results/checkpoints/b3_block_shared_touch_monolithic_mlp_s42_retry1.pt"
STUDENTS = {
    "t2_block_mst_s42": ("jacobian_mst_block", False, False),
    "t2_block_thumb_distill_s42": ("thumb_star", True, False),
    "t2_block_mst_distill_s42": ("jacobian_mst_block", True, False),
    "t2_block_mst_distill_specnorm_s42": ("jacobian_mst_block", True, True),
}
BASELINES = {f"phase1_{model}_s42" for model in
             ("monolithic_mlp", "full_graph", "thumb_star", "palm_star")}
MODES = (
    "none",
    *(f"lock_finger:{node}" for node in ("ff", "mf", "rf", "lf")),
    *(f"touch_noise:{node}:{sigma}" for node in AGENTS[:-1] for sigma in (0.5, 1.0, 2.0, 4.0)),
    *(f"touch_dropout:{node}" for node in AGENTS[:-1]),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_outcome(outcome, first_seed):
    scores = outcome["episode_final_success"]
    require(outcome["first_seed"] == first_seed and outcome["episodes"] == 100,
            "Evaluation reset schedule or episode budget changed")
    require(len(scores) == 100 and all(value in (0, 1) for value in scores),
            "Invalid official final-step success vector")
    require(outcome["successes"] == sum(scores)
            and outcome["success_rate"] == sum(scores) / 100, "Success count mismatch")
    require(all(math.isfinite(outcome[key]) for key in
                ("success_rate", "mean_return", "median_final_rotation_error_rad", "elapsed_s")),
            "Nonfinite evaluation result")
    require(outcome["elapsed_s"] > 0, "Evaluation duration must be measured and positive")


def verify_evaluation(run):
    name = run["metadata"]["run_name"]
    require(run["complete"], f"Incomplete frozen evaluation: {name}")
    require(digest(run["metadata"]["checkpoint"]) == run["metadata"]["checkpoint_sha256"],
            f"Evaluated checkpoint changed: {name}")
    require(set(run["fault_conditions"]) == set(MODES), f"Incomplete fault modes: {name}")
    verify_outcome(run["healthy_b5"], 420_000_000)
    conditions = run["fault_conditions"]
    for outcome in conditions.values():
        verify_outcome(outcome, 240_000_000)
    groups = {}
    for mode in MODES:
        kind, *parts = mode.split(":")
        group = f"touch_noise:{parts[1]}" if kind == "touch_noise" else kind
        groups.setdefault(group, []).append(mode)
    require(set(run["fault_aggregate"]) == set(groups), "Missing fault aggregate")
    healthy = conditions["none"]["success_rate"]
    for group, modes in groups.items():
        row = run["fault_aggregate"][group]
        rate = mean(conditions[mode]["success_rate"] for mode in modes)
        ratio = rate / healthy if healthy else None
        require(row["fault_modes"] == modes and row["success_rate"] == rate
                and row["retention_ratio"] == ratio and row["healthy_denominator"] == healthy,
                f"Fault success/paired retention mismatch: {name}/{group}")
    outcomes = [run["healthy_b5"], *conditions.values()]
    new_steps = 100 * sum(row["episodes"] for row in outcomes
                          if row["source"] == "new_t2_frozen_evaluation")
    reused_steps = 100 * sum(row["episodes"] for row in outcomes
                             if row["source"] != "new_t2_frozen_evaluation")
    require(run["new_evaluation_steps"] == new_steps
            and run["reused_evaluation_steps"] == reused_steps, "Evaluation ledger mismatch")
    return new_steps, reused_steps


def verify_student(run, gate_row, teacher_hash, tree):
    name = run["run_name"]
    model, distilled, spectral = STUDENTS[name]
    require(run["status"] == "evaluated" and run["steps"] == 1_000_000
            and run["updates"] == 123_800, f"Incomplete fixed-budget student: {name}")
    checkpoint_hash = digest(run["checkpoint"])
    records = [json.loads(line) for line in Path(run["log"]).read_text().splitlines()]
    config, final = records[0], records[-1]
    require(config["event"] == "config" and final["event"] == "holdout",
            f"Missing config/final holdout: {name}")
    require(checkpoint_hash == run["checkpoint_sha256"] == final["checkpoint_sha256"]
            == gate_row["metadata"]["checkpoint_sha256"], f"Checkpoint hash mismatch: {name}")
    require(digest(run["trajectories"]) == run["trajectories_sha256"],
            f"Final training trajectory changed: {name}")
    require(final["steps"] == 1_000_000 and final["updates"] == 123_800
            and final["eval_steps"] == run["eval_steps"], f"Training log budget mismatch: {name}")
    args = config["args"]
    require(args["model"] == model and args["seed"] == 42 and args["task"] == "BlockRotateZ"
            and args["reward"] == "sparse" and args["obs_regime"] == "shared"
            and not args["mask_touch"] and args["fixed_budget"] and not args["resume"]
            and args.get("fault_mode", "none") == "none" and config["hz"] == 25
            and config["horizon"] == 100 and args["steps"] == 1_000_000,
            f"Student protocol differs from healthy native 25 Hz: {name}")
    require(bool(args["teacher_ckpt"]) == distilled
            and args["msg_spectral_norm"] == spectral, f"Ablation flags mismatch: {name}")
    require(config["sample_budget"]["fault_training_steps"] == 0, "Fault labels in training")
    eval_steps = 100 * sum(row["episodes"] for row in records
                           if row["event"] in ("validation", "holdout"))
    require(eval_steps == final["eval_steps"], "Internal evaluation accounting mismatch")
    after = []
    if distilled:
        require(args["teacher_ckpt"] == TEACHER and args["distill_coef"] == 0.1
                and args["distill_end_steps"] == 500_000, "Distillation teacher/schedule changed")
        teacher = config["distillation"]["teacher"]
        require(teacher["checkpoint"] == TEACHER and teacher["checkpoint_sha256"] == teacher_hash
                and teacher["steps"] == 1_000_000 and teacher["seed"] == 42,
                "Teacher differs from the approved complete seed-42 checkpoint")
        after = [row for row in records if row["event"] == "validation"
                 and row["steps"] >= args["distill_end_steps"]]
        require(bool(after), "No post-annealing training evidence")
        for row in after:
            stats = row["metrics"]
            require(stats["distill_kl"] == stats["distill_weight"]
                    == stats["distill_weighted_kl"] == 0.0
                    and stats["actor_loss"] == stats["sac_actor_loss"],
                    f"Distillation persisted after cutoff: {name}/{row['steps']}")
    else:
        require(args["distill_coef"] == 0 and config["distillation"]["teacher"] is None,
                "Undistilled cell contains a teacher")
    saved = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
    require(saved["config"] == config, "Checkpoint configuration differs from training log")
    require("teacher" not in saved["learner"]
            and not any("teacher" in key for key in saved["learner"]["actor"]),
            "Teacher parameters leaked into deployment state")
    if distilled:
        require(saved["learner"]["distillation"]["env_steps"] == 1_000_000,
                "Saved annealing progress differs from completed student budget")
    policy, _ = load_actor_checkpoint(run["checkpoint"], expected_progress=(1_000_000, 123_800))
    actor = policy.actor
    counts = actor.compute_counts()
    require(counts["undirected_edges"] == 5 and counts["communication_scalars"] == 160
            and counts["communication_bits"] == 5120 and counts["message_rounds"] == 1
            and counts["msg_dim"] == 16, "Student message budget changed")
    require(counts["total_parameters"] == sum(parameter.numel() for parameter in actor.parameters()),
            "Allocated parameter count mismatch")
    for key, value in counts.items():
        require(gate_row["compute"][key] == value, f"Gate/model compute mismatch: {name}/{key}")
    require(config["actor_parameters"] == counts["total_parameters"]
            and config["actor_dense_flops_deterministic"] == counts["deterministic_flops"]
            and config["actor_dense_flops_stochastic"] == counts["stochastic_flops"],
            "Training parameter/FLOP ledger differs from actual actor")
    links = adjacency_matrix(actor.topology, edges=actor.topology_edges)
    actual_links = np.zeros((6, 6), dtype=bool)
    actual_links[actor.receivers.numpy(), actor.senders.numpy()] = True
    require(np.array_equal(links, actual_links), "Saved routing buffers differ from declared graph")
    if model.startswith("jacobian_mst"):
        require(config["architecture"]["topology_edges"] == tree
                and actor.topology_edges == tree, "Serialized tree differs from frozen T1 selection")
    forbidden = ~(links | np.eye(6, dtype=bool))
    for kind in ("private_mean_frobenius", "private_rms_frobenius",
                 "touch_mean_frobenius", "touch_rms_frobenius"):
        matrix = np.asarray(gate_row["jacobian"][kind])
        require(matrix.shape == (6, 6) and np.isfinite(matrix).all()
                and np.count_nonzero(matrix[forbidden]) == 0, "Forbidden measured Jacobian block")
    require(tuple(actor.messages.weight.shape) == (6, 64, 16), "Message matrix dimensions changed")
    norms = torch.linalg.svdvals(actor.messages.weight.double())[:, 0].tolist()
    require(all(math.isfinite(value) for value in norms), "Nonfinite message spectrum")
    if spectral:
        require(max(norms) <= 1.001, "Spectral-normalized sender exceeds required bound")
    return {
        "run_name": name, "checkpoint": run["checkpoint"], "checkpoint_sha256": checkpoint_hash,
        "steps": final["steps"], "updates": final["updates"], "internal_eval_steps": eval_steps,
        "logged_pure_sac_validation_points": len(after),
        "first_logged_pure_sac_steps": after[0]["steps"] if after else None,
        "message_spectral_norms_by_node": dict(zip(AGENTS, norms, strict=True)),
        "max_message_spectral_norm": max(norms), "spectral_constraint_enabled": spectral,
        "serialized_topology_edges": config["architecture"].get("topology_edges"),
        "actual_edges": np.argwhere(np.triu(actual_links, 1)).tolist(),
        "counts": counts, "sample_budget": config["sample_budget"],
    }


def verify():
    torch.set_num_threads(1)
    training, gate = read(TRAINING), read(GATE)
    require(training["complete"] and gate["complete"], "Finish all T2 training/evaluation first")
    require(not training["stage_t3_authorized"], "T3 unexpectedly authorized")
    runs = {row["run_name"]: row for row in training["runs"]}
    evaluated = {row["metadata"]["run_name"]: row for row in gate["runs"]}
    require(set(runs) == set(STUDENTS) and len(training["runs"]) == 4, "Expected four T2 students")
    require(set(evaluated) == BASELINES | set(STUDENTS) and len(gate["runs"]) == 8
            and set(gate["required_runs"]) == set(evaluated) and not gate["missing_runs"],
            "Expected all four Phase 1 references and four T2 students")
    teacher_hash = digest(TEACHER)
    phase1 = read(LOGS / "b5_reevaluation.json")
    approved = [r for r in phase1["runs"] if r["checkpoint"] == TEACHER]
    require(len(approved) == 1 and approved[0]["checkpoint_sha256"] == teacher_hash
            and approved[0]["steps"] == 1_000_000 and approved[0]["seed"] == 42
            and training["teacher_checkpoint"] == TEACHER
            and training["teacher_sha256"] == teacher_hash, "Approved teacher hash changed")
    calibration = Path(training["topology_calibration"])
    require(digest(calibration) == training["topology_calibration_sha256"], "T1 calibration changed")
    t1 = read(calibration)
    tree = t1["tasks"]["BlockRotateZ"]["jacobian_mst"]["edges"]
    evaluation_steps = [verify_evaluation(row) for row in evaluated.values()]
    fresh_eval = sum(row[0] for row in evaluation_steps)
    archived_eval = sum(row[1] for row in evaluation_steps)
    require(fresh_eval == gate["new_evaluation_steps"]
            and archived_eval == gate["reused_evaluation_steps"], "Aggregate evaluation ledger mismatch")
    students = [verify_student(row, evaluated[name], teacher_hash, tree) for name, row in runs.items()]
    compatibility = verify_fingerprints()
    protected = read(LOGS / "t1_protected_files.json")["sha256"]
    changed = [path for path, expected in protected.items() if digest(path) != expected]
    require(not changed, f"Protected files changed: {changed}")
    spec = ShadowHandSpec.load()
    with gym.make(spec.env_ids["BlockRotateZ"]["sparse"]) as env:
        env.reset(seed=42)
        spec.verify_live(env)
        native = env.unwrapped
        physics = {"env_id": env.spec.id, "hz": 1 / native.dt,
                   "physics_dt": native.model.opt.timestep, "substeps": native.n_substeps,
                   "horizon": env.spec.max_episode_steps, "reset_only_no_transitions": True}
    require(physics["hz"] == 25 and physics["physics_dt"] == 0.002
            and physics["substeps"] == 20 and physics["horizon"] == 100, "Native physics changed")
    new_train = sum(row["steps"] for row in students)
    internal_eval = sum(row["internal_eval_steps"] for row in students)
    require(new_train == training["student_training_steps_planned"] == 4_000_000
            and training["reused_teacher_training_steps_unique"] == 1_000_000
            and training["inherited_topology_design_teacher_steps"]
            == t1["inherited_teacher_training_steps"] == 6_000_000, "Inherited training ledger mismatch")
    return {
        "complete": True, "source_sha256": {str(path): digest(path) for path in
            (TRAINING, GATE, calibration, LOGS / "t1_phase1_fingerprints.json",
             LOGS / "t1_protected_files.json")},
        "phase1_checkpoint_fingerprints_verified": compatibility,
        "protected_file_hashes_verified": len(protected), "physics": physics,
        "approved_teacher": {"path": TEACHER, "sha256": teacher_hash},
        "training_runs_verified": len(students), "evaluation_runs_verified": len(evaluated),
        "students": students,
        "budget": {
            "new_student_training_steps": new_train,
            "new_training_internal_evaluation_steps": internal_eval,
            "new_frozen_evaluation_steps": fresh_eval,
            "new_environment_steps_total": new_train + internal_eval + fresh_eval,
            "reused_archived_evaluation_steps": archived_eval,
            "unique_reused_distillation_teacher_training_steps": 1_000_000,
            "inherited_topology_design_teacher_training_steps": 6_000_000,
            "unique_training_lineage_steps_including_design": new_train + 6_000_000,
            "note": "The same 1M teacher is reused by three students and is already one of the "
                    "six T1 design teachers. Do not add either reuse count repeatedly. Historical "
                    "reference actor training and historical teacher evaluation are not new T2 steps.",
            "verification_environment_steps": 0,
        },
        "gate_scope": "Integrity, compatibility, physical protocol and measured budgets; no "
                      "post-hoc performance threshold and no T3 authorization.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOGS / "t2_validation.json")
    args = parser.parse_args()
    if not args.output.name.startswith("t2_"):
        parser.error("Use a t2_ output path; archived B logs are protected")
    report = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"Verified {report['training_runs_verified']} students, "
          f"{report['evaluation_runs_verified']} frozen comparisons, "
          f"{report['phase1_checkpoint_fingerprints_verified']} legacy checkpoints and "
          f"{report['protected_file_hashes_verified']} protected files")


if __name__ == "__main__":
    main()
