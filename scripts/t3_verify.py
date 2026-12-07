"""Read-only final T3 audit; write only the new t3_validation.json receipt.

Run after training, evaluation, rendering and visual review have finished. This
recomputes checkpoint actions/Jacobians, but performs no training or rollouts.
"""

import argparse
import copy
import json
import math
import re
import subprocess
from itertools import permutations
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from check_phase1_compatibility import verify_fingerprints
from PIL import Image
from t3_evaluate import (
    BASELINES,
    FAULT_BASELINES,
    FIRST_B4,
    FIRST_B5,
    MODES,
    archived_outcome,
    checked_metadata,
    compute_counts,
    definitions,
    protocol,
    read_sources,
    receipt_path,
    state_bank,
    t2_receipt,
    validate_jacobian,
    validate_receipt,
)
from t3_protocol import (
    MANIFEST,
    REUSED,
    SEEDS,
    STEPS,
    TASK_MODELS,
    UPDATES,
    assert_hashes,
    build_training_manifest,
    digest,
    read_json,
    validate_student,
)

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.topology import adjacency_matrix
from dexcollab.utils.theory import compute_jacobian_coupling

LOGS = Path("results/logs")
MATRIX = LOGS / "t3_matrix.json"
FAULTS = LOGS / "t3_fault_tolerance.json"
FIGURES = LOGS / "t3_figures.json"
PROTECTED = LOGS / "t3_protected_files.json"
VISUAL = LOGS / "t3_visual_review.json"
MATRIX_KEYS = (
    "private_mean_frobenius", "private_rms_frobenius",
    "touch_mean_frobenius", "touch_rms_frobenius",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, label):
    """Compare scientific numbers tolerantly, all identifiers and inventories exactly."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(),
                f"Different fields: {label}")
        for key in expected:
            same(actual[key], expected[key], f"{label}/{key}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected),
                f"Different inventory length: {label}")
        for index, value in enumerate(expected):
            same(actual[index], value, f"{label}/{index}")
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                f"Different numeric result: {label}: {actual} != {expected}")
    else:
        require(actual == expected, f"Different value: {label}: {actual} != {expected}")


def verify_stats(record, values, label):
    """Independently verify per-seed order, arithmetic mean and sample SD (not SEM)."""
    values = [float(value) for value in values]
    require(len(values) == 3 and all(math.isfinite(value) for value in values),
            f"Expected three finite seed values: {label}")
    average = sum(values) / 3
    sd = math.sqrt(sum((value - average) ** 2 for value in values) / 2)
    expected = {"values": values, "mean": average, "sd": sd}
    if "n" in record:
        expected["n"] = 3
    same(record, expected, label)


def indexed(rows, keys, label):
    result = {tuple(row[key] for key in keys): row for row in rows}
    require(len(result) == len(rows), f"Duplicate entries: {label}")
    return result


def verify_training(training):
    require(training["complete"], "Finish all authorized training before final validation")
    expected = build_training_manifest()
    same(training["protocol"], expected["protocol"], "training protocol")
    same(training["planned_budget"], expected["planned_budget"], "planned sample budget")
    same(training["teachers"], expected["teachers"], "same-seed teacher inventory")
    same(training["mst_selections"], expected["mst_selections"], "T1 fixed tree selections")
    assert_hashes(training["source_artifact_sha256"])
    assert_hashes(training["training_source_sha256"])
    same(training["training_source_sha256"], expected["training_source_sha256"],
         "frozen source inventory")
    expected_rows = indexed(expected["runs"], ("cell_id",), "expected students")
    actual = indexed(training["runs"], ("cell_id",), "completed students")
    same(sorted(actual), sorted(expected_rows), "authorized fifteen students")
    checked = []
    for key, row in actual.items():
        frozen = expected_rows[key]
        for field in (
            "cell_id", "run_name", "task", "model", "checkpoint_model", "seed", "source_stage",
            "reused_training", "checkpoint", "trajectories", "log", "teacher_checkpoint",
            "teacher_sha256", "teacher_training_steps", "new_training_steps_planned",
            "inherited_topology_design_steps",
        ):
            same(row[field], frozen[field], f"{key}/{field}")
        refreshed = copy.deepcopy(row)
        require(validate_student(refreshed, training["protocol"]), f"Incomplete student: {key}")
        same(row, refreshed, f"completed training measurements {key}")
        records = [json.loads(line) for line in Path(row["log"]).read_text().splitlines()]
        internal_steps = 100 * sum(record["episodes"] for record in records
                                   if record["event"] in ("validation", "holdout"))
        require(internal_steps == row["eval_steps"], f"Internal evaluation ledger changed: {key}")
        saved = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
        learner = saved["learner"]
        require("teacher" not in learner and not any("teacher" in name for name in learner["actor"]),
                f"Deployment checkpoint contains teacher parameters: {key}")
        require(learner["distillation"]["env_steps"] == STEPS,
                f"Saved distillation cutoff progress differs: {key}")
        checked.append({field: row[field] for field in (
            "cell_id", "checkpoint", "checkpoint_sha256", "teacher_checkpoint", "teacher_sha256",
            "reused_training", "steps", "updates", "eval_steps", "post_annealing_validation_points",
        )})
    require(sum(row["reused_training"] for row in training["runs"]) == len(REUSED) == 2,
            "Expected exactly two unchanged T2 reuses")
    return checked


def verify_outcome_source(outcome, sources, definition, panel, mode="none"):
    archived = archived_outcome(sources, definition, panel, mode)
    if outcome["source"] == "new_t3_frozen_evaluation":
        require(archived is None, "Previously measured paired outcome was rerun without provenance")
    else:
        require(archived is not None, "Claimed reuse has no matching archived checkpoint/protocol")
        same(outcome, archived, f"archive reuse {definition['run_id']}/{panel}/{mode}")


def verify_actor(definition, receipt, sources, banks, spec):
    name = definition["run_id"]
    require(digest(definition["checkpoint"]) == definition["checkpoint_sha256"],
            f"Frozen checkpoint changed: {name}")
    policy, meta = load_actor_checkpoint(definition["checkpoint"],
                                         expected_progress=(STEPS, UPDATES))
    same(receipt["metadata"], checked_metadata(definition, meta, sources), f"actor metadata {name}")
    actual = compute_counts(policy.actor)
    # The shared T2 helper supplies generic prose; T3 records the narrower,
    # measured actor-only timing scope. Keep every numeric/structural count
    # recomputed from the weights and validate the T3 annotation separately.
    actual["dense_flop_convention"] = (
        "Two FLOPs per dense multiply-add; routing and activations excluded from dense FLOPs. "
        "Actor-only eager latency includes in-actor operations, excludes environment and "
        "observation preprocessing. All T3 actors have spectral constraint disabled."
    )
    for key, value in actual.items():
        same(receipt["compute"][key], value, f"actor compute {name}/{key}")
    require(actual["total_parameters"] == sum(p.numel() for p in policy.actor.parameters()),
            f"Allocated parameter count differs: {name}")
    graph = hasattr(policy.actor, "receivers")
    edges = None
    if graph:
        actor = policy.actor
        declared = adjacency_matrix(actor.topology, edges=actor.topology_edges)
        routing = np.zeros((6, 6), dtype=bool)
        routing[actor.receivers.cpu().numpy(), actor.senders.cpu().numpy()] = True
        require(np.array_equal(routing, declared), f"Actual routing differs from declared graph: {name}")
        require(np.array_equal(routing, adjacency_matrix(definition["model"])),
                f"Actual routing differs from comparison label: {name}")
        require(actor.message_rounds == 1 and actor.msg_dim == 16,
                f"Communication rounds/dimension changed: {name}")
        require(not meta["architecture"].get("msg_spectral_norm", False),
                f"Unexpected spectral normalization in T3 cohort: {name}")
        edges = np.argwhere(np.triu(routing, 1)).tolist()
        require(actual["communication_scalars"] == 2 * len(edges) * 16,
                f"Measured bandwidth differs from actual active edges: {name}")
    bank, times = banks[definition["task"]]
    if definition["fault_required"]:
        expected_source = sources["provenance"]["t2"] if t2_receipt(sources, definition) else {
            "origin": "new_t3_autodiff", "state_bank": sources["provenance"]["t1"],
        }
        same(receipt["jacobian_source"], expected_source, f"Jacobian trajectory provenance {name}")
        coupling = compute_jacobian_coupling(policy, spec, *bank, times=times)
        validate_jacobian(coupling, policy.actor)
        validate_jacobian(receipt["jacobian"], policy.actor)
        for key, value in coupling.items():
            np.testing.assert_allclose(receipt["jacobian"][key], value, rtol=1e-6, atol=1e-9,
                                       err_msg=f"Recomputed physical-state Jacobian differs: {name}/{key}")
        measured = receipt["jacobian"]
        same(measured["mean_off_source_private_norm"],
             sum(measured["other_nodes_mean_frobenius"]) / 6, f"mean private coupling {name}")
        same(measured["rms_off_source_private_norm"],
             math.sqrt(sum(x * x for x in measured["other_nodes_rms_frobenius"]) / 6),
             f"RMS private coupling {name}")
        frames = coupling["frames"]
    elif graph:
        # Independent automatic differentiation on each remaining loaded graph actor,
        # including Egg and the No-Comm/Adjacent-Chain references omitted from B4.
        sampled = tuple(value[:1, :1] for value in bank)
        coupling = compute_jacobian_coupling(policy, spec, *sampled, times=[0])
        frames = coupling["frames"]
    else:
        frames = 0
    return {"run_id": name, "checkpoint_sha256": definition["checkpoint_sha256"],
            "actual_edges": edges, "autodiff_states": frames,
            "forbidden_blocks_exact_zero": True if graph else None,
            "counts": actual}


def verify_fault_aggregates(receipt):
    conditions = receipt["fault_conditions"]
    require(set(conditions) == set(MODES) and len(conditions) == 30,
            "A complete B4 panel needs all thirty paired modes")
    groups = {}
    for mode in MODES:
        kind, *parts = mode.split(":")
        group = f"touch_noise:{parts[1]}" if kind == "touch_noise" else kind
        groups.setdefault(group, []).append(mode)
    require(set(receipt["fault_aggregate"]) == set(groups), "Missing B4 fault class")
    healthy = conditions["none"]["success_rate"]
    for group, modes in groups.items():
        average = sum(conditions[mode]["success_rate"] for mode in modes) / len(modes)
        row = receipt["fault_aggregate"][group]
        same(row["success_rate"], average, f"equal-weight {group}")
        same(row["retention_ratio"], average / healthy if healthy else None,
             f"within-seed B4 healthy denominator {group}")
        same(row["healthy_denominator"], healthy, f"paired healthy {group}")
        same(row["fault_modes"], modes, f"fault modes {group}")


def verify_cohorts(matrix, faults, receipts):
    groups = {}
    for receipt in receipts:
        metadata = receipt["metadata"]
        groups.setdefault((metadata["task"], metadata["policy_id"]), []).append(receipt)
    for rows in groups.values():
        rows.sort(key=lambda row: row["metadata"]["seed"])
        require([row["metadata"]["seed"] for row in rows] == list(SEEDS),
                "Missing or duplicated paired training seed")
    cohorts = indexed(matrix["model_by_task"], ("task", "policy_id"), "B5 cohorts")
    require(cohorts.keys() == groups.keys() and len(cohorts) == 17, "Expected all seventeen B5 cohorts")
    for key, rows in groups.items():
        cohort = cohorts[key]
        same(cohort["seeds"], list(SEEDS), f"cohort seed order {key}")
        same(cohort["run_ids"], [row["metadata"]["run_id"] for row in rows], f"cohort identity {key}")
        verify_stats(cohort["success_rate"], [row["healthy_b5"]["success_rate"] for row in rows],
                     f"B5 {key}")
        for row in rows:
            same(row["compute"], cohort["compute"], f"same-cohort compute {key}")
        for device, stats in cohort["profiles"].items():
            verify_stats(stats, [row["profiles"][device]["mean_forward_ms"] for row in rows],
                         f"same-device latency {key}/{device}")
    fault_rows = indexed(faults["model_by_fault_class"], ("policy_id", "fault_class"), "B4 cohorts")
    jacobians = indexed(faults["jacobian_by_model"], ("policy_id",), "Jacobian cohorts")
    block = {policy: rows for (task, policy), rows in groups.items()
             if task == "BlockRotateZ" and rows[0]["metadata"]["fault_required"]}
    require(len(block) == 7 and len(fault_rows) == 49 and len(jacobians) == 7,
            "Expected seven Block actors by seven B4 conditions")
    for policy, rows in block.items():
        for kind in rows[0]["fault_aggregate"]:
            row = fault_rows[policy, kind]
            same(row["seeds"], list(SEEDS), "B4 cohort seed order")
            for metric in ("success_rate", "retention_ratio"):
                values = [receipt["fault_aggregate"][kind][metric] for receipt in rows]
                if None in values:
                    require(row[metric] is None, "Undefined retention must remain null")
                else:
                    verify_stats(row[metric], values, f"B4 {policy}/{kind}/{metric}")
        row = jacobians[policy,]
        for metric in ("mean_off_source_private_norm", "rms_off_source_private_norm"):
            verify_stats(row[metric], [receipt["jacobian"][metric] for receipt in rows],
                         f"Jacobian {policy}/{metric}")
        for metric in MATRIX_KEYS:
            values = np.asarray([receipt["jacobian"][metric] for receipt in rows])
            same(row[metric], {"per_seed": values.tolist(), "mean": values.mean(axis=0).tolist(),
                               "sd": values.std(axis=0, ddof=1).tolist()},
                 f"Jacobian matrix statistics {policy}/{metric}")
    verify_contrasts(matrix["paired_contrasts"], matrix["model_by_task"], False)
    verify_contrasts(faults["paired_contrasts"], faults["model_by_fault_class"], True)


def verify_contrasts(contrasts, cohorts, fault):
    expected = {}
    for actor, reference in permutations(cohorts, 2):
        condition = actor.get("fault_class", "healthy_b5")
        if actor["task"] == reference["task"] and condition == reference.get("fault_class", "healthy_b5"):
            expected[actor["task"], condition, actor["policy_id"], reference["policy_id"]] = actor, reference
    found = indexed(contrasts, ("task", "condition", "actor", "reference"), "paired contrasts")
    require(found.keys() == expected.keys(), "Incomplete or unpaired contrast inventory")
    for key, (actor, reference) in expected.items():
        record = found[key]
        same(record["seeds"], list(SEEDS), "contrast seed order")
        for metric in ("success_rate", "retention_ratio") if fault else ("success_rate",):
            if actor[metric] is None or reference[metric] is None:
                require(record[metric] is None, "Undefined paired retention must remain null")
            else:
                values = [x - y for x, y in zip(actor[metric]["values"], reference[metric]["values"],
                                              strict=True)]
                verify_stats(record[metric], values, f"paired contrast {key}/{metric}")


def verify_ledgers(training, matrix, faults, receipts):
    new_students = [row for row in training["runs"] if not row["reused_training"]]
    reused_students = [row for row in training["runs"] if row["reused_training"]]
    require(len(new_students) == 13 and len(reused_students) == 2, "Training reuse count changed")
    expected = {
        "new_t3_student_steps": sum(row["steps"] for row in new_students),
        "reused_t2_student_steps": sum(row["steps"] for row in reused_students),
        "new_t3_internal_eval_steps": sum(row["eval_steps"] for row in new_students),
        "reused_t2_internal_eval_steps": sum(row["eval_steps"] for row in reused_students),
        "unique_existing_teacher_steps": sum({row["teacher_sha256"]: row["teacher_training_steps"]
                                              for row in training["runs"]}.values()),
    }
    require(expected["new_t3_student_steps"] == 13_000_000
            and expected["reused_t2_student_steps"] == 2_000_000
            and expected["unique_existing_teacher_steps"] == 6_000_000,
            "New/reused student or unique teacher ledger changed")
    for key, value in expected.items():
        same(matrix["training_budget"][key], value, f"training budget {key}")
    healthy_new = healthy_reuse = all_new = all_reuse = fault_new = fault_reuse = 0
    for row in receipts:
        new = reused = 0
        for index, outcome in enumerate([row["healthy_b5"], *row["fault_conditions"].values()]):
            steps = 100 * outcome["episodes"]
            fresh = outcome["source"] == "new_t3_frozen_evaluation"
            new += steps if fresh else 0
            reused += 0 if fresh else steps
            if index == 0:
                healthy_new += steps if fresh else 0
                healthy_reuse += 0 if fresh else steps
            else:
                fault_new += steps if fresh else 0
                fault_reuse += 0 if fresh else steps
        same(row["new_evaluation_steps"], new, "receipt new evaluation steps")
        same(row["reused_evaluation_steps"], reused, "receipt reused evaluation steps")
        all_new += new
        all_reuse += reused
    same(matrix["evaluation_budget"], {
        "new_healthy_b5_steps": healthy_new, "reused_healthy_b5_steps": healthy_reuse,
        "new_all_frozen_steps": all_new, "reused_all_frozen_steps": all_reuse,
    }, "frozen evaluation budget")
    same(faults["new_fault_evaluation_steps"], fault_new, "new B4 budget")
    same(faults["reused_fault_evaluation_steps"], fault_reuse, "reused B4 budget")
    require(healthy_new + healthy_reuse == 51 * 100 * 100
            and fault_new + fault_reuse == 21 * 30 * 100 * 100,
            "Evaluation coverage does not match the complete paired matrix")
    return expected | {"new_frozen_evaluation_steps": all_new,
                       "reused_frozen_evaluation_steps": all_reuse,
                       "topology_design_teacher_steps_overlap_existing_teachers": 6_000_000,
                       "new_teacher_training_steps": 0}


def verify_figures(matrix, faults, training, sources):
    from t3_render_results import (
        compute_ledger,
        figure6_data,
        figure7_data,
        grouped_runs,
        poppler_tool,
    )

    document = read_json(FIGURES)
    assert_hashes(document["sources"])
    same(document["figure6_data"], figure6_data(sources["t1"], sources["b5"]), "figure 6 data")
    same(document["figure7_data"], figure7_data(grouped_runs(matrix), grouped_runs(faults)),
         "figure 7 data")
    same(document["budget"], compute_ledger(training, matrix, faults), "report ledger")
    report = document["report"]
    require(report["path"] == "results/summary_final.md" and digest(report["path"]) == report["sha256"],
            "Final report changed after rendering its logged data")
    require(set(document["figures"]) == {"fig6", "fig7"}, "Expected exactly two final core figures")
    hashes = {}
    stems = {"fig6": "fig6_theory_cut_alignment", "fig7": "fig7_closed_loop_showdown"}
    for name, artifact in document["figures"].items():
        for kind in ("png", "pdf"):
            output = artifact["outputs"][kind]
            require(output["path"] == f"results/figures/{stems[name]}.{kind}",
                    "Unexpected final figure output path")
            require(digest(output["path"]) == output["sha256"], "Final figure hash changed")
            hashes[output["path"]] = output["sha256"]
        with Image.open(artifact["outputs"]["png"]["path"]) as image:
            image.verify()
            same(list(image.size), artifact["png_size_pixels"], "PNG dimensions")
            dpi = image.info.get("dpi", ())
            require(len(dpi) == 2 and all(abs(value - 300) < 0.1 for value in dpi),
                    "Final figure must encode 300 DPI")
            same(list(dpi), artifact["png_dpi"], "PNG resolution provenance")
        information = subprocess.check_output(
            [poppler_tool("pdfinfo"), artifact["outputs"]["pdf"]["path"]], text=True)
        pages = re.search(r"^Pages:\s+(\d+)\s*$", information, re.MULTILINE)
        require(pages is not None and int(pages.group(1)) == artifact["pdf_pages"] == 1,
                "Each final PDF must contain exactly one page")
    review = read_json(VISUAL)
    require(review["complete"], "Final figure visual inspection is incomplete")
    assert_hashes(review["sha256"])
    for path, checksum in hashes.items():
        require(review["sha256"].get(path) == checksum, "Visual review predates final figure")
    return {"artifacts": hashes, "visual_review_sha256": digest(VISUAL), "report": report}


def verify_git_artifacts():
    """Reject accidentally tracked checkpoints, temporary files or oversized new outputs."""
    base = read_json(PROTECTED)["base_commit"]
    paths = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=A", base, "--"], text=True).splitlines()
    for name in paths:
        path = Path(name)
        require(path.is_file(), f"New tracked artifact is missing: {name}")
        require(path.stat().st_size < 25 * 1024 * 1024, f"Oversized newly tracked artifact: {name}")
        require(path.suffix not in (".pt", ".npz", ".tmp", ".lock")
                and not name.startswith(("tmp/", "results/checkpoints/")),
                f"Temporary data or checkpoint accidentally tracked: {name}")
    return {"base_commit": base, "newly_tracked_paths_checked": paths,
            "maximum_new_tracked_file_bytes": 25 * 1024 * 1024}


def verify():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    training, matrix, faults = map(read_json, (MANIFEST, MATRIX, FAULTS))
    protected = read_json(PROTECTED)["sha256"]
    require(len(protected) >= 383, "Protected inventory lost previously frozen files")
    assert_hashes(protected)
    students = verify_training(training)
    require(matrix["complete"] and matrix["expected_runs"] == 51 and not matrix["missing_runs"],
            "Finish all fifty-one frozen B5 evaluations")
    require(faults["complete"] and faults["expected_runs"] == 21 and not faults["missing_runs"],
            "Finish all twenty-one complete B4 panels")
    require(matrix["training_manifest_sha256"] == digest(MANIFEST),
            "B5 aggregate predates final training manifest")
    sources = read_sources()
    same(matrix["sources"], sources["provenance"], "B5 archive provenance")
    same(faults["protocol"], protocol(sources, "BlockRotateZ"), "B4 protocol")
    planned = definitions(sources, training)
    expected = {(task, model, seed, False) for task in TASK_MODELS for model in BASELINES for seed in SEEDS}
    expected |= {(task, model, seed, True) for task, models in TASK_MODELS.items()
                 for model in models for seed in SEEDS}
    require({(row["task"], row["model"], row["seed"], row["distillation"]) for row in planned} == expected,
            "Authorized Phase 1/student comparison matrix changed")
    banks = {task: state_bank(sources, task) for task in TASK_MODELS}
    spec = ShadowHandSpec.load()
    receipts, actors = [], []
    for definition in planned:
        path = receipt_path(definition)
        receipt = read_json(path)
        require(receipt["complete"], f"Incomplete paired evaluation: {path}")
        validate_receipt(receipt, definition, protocol(sources, definition["task"]))
        require(receipt["evaluation_code_sha256"] == digest("scripts/t3_evaluate.py"),
                "Evaluation source changed after a frozen receipt")
        verify_outcome_source(receipt["healthy_b5"], sources, definition, "healthy_b5")
        for mode, outcome in receipt["fault_conditions"].items():
            verify_outcome_source(outcome, sources, definition, "fault_b4", mode)
        if definition["fault_required"]:
            verify_fault_aggregates(receipt)
        actors.append(verify_actor(definition, receipt, sources, banks, spec))
        receipts.append(receipt)
    slim = [{key: row[key] for key in ("protocol", "metadata", "healthy_b5", "compute", "profiles",
                                      "new_evaluation_steps", "reused_evaluation_steps")}
            for row in receipts]
    same(matrix["runs"], slim, "B5 aggregate versus full receipts")
    block = [row for row in receipts if row["metadata"]["fault_required"]]
    same(faults["runs"], block, "B4 aggregate versus full receipts")
    required = set(FAULT_BASELINES) | {model + "+kl" for model in TASK_MODELS["BlockRotateZ"]}
    require({row["metadata"]["policy_id"] for row in block} == required and len(block) == 21,
            "Block fault actor inventory changed")
    verify_cohorts(matrix, faults, receipts)
    budget = verify_ledgers(training, matrix, faults, receipts)
    figures = verify_figures(matrix, faults, training, sources)
    physics = []
    for task in TASK_MODELS:
        with gym.make(spec.env_ids[task]["sparse"]) as env:
            env.reset(seed=42)
            spec.verify_live(env)
            native = env.unwrapped
            measured = {"task": task, "hz": 1 / native.dt,
                        "physics_dt": native.model.opt.timestep, "substeps": native.n_substeps,
                        "horizon": env.spec.max_episode_steps}
            require(measured["hz"] == 25 and measured["physics_dt"] == .002
                    and measured["substeps"] == 20 and measured["horizon"] == 100,
                    "Official native Shadow Hand physics changed")
            physics.append(measured)
    compatibility = verify_fingerprints()
    require(compatibility == 72, "Expected all seventy-two original action fingerprints")
    assert_hashes(protected)
    assert_hashes(training["training_source_sha256"])
    git_artifacts = verify_git_artifacts()
    return {
        "complete": True, "validation_code_sha256": digest(__file__),
        "source_sha256": {str(path): digest(path) for path in (
            MANIFEST, MATRIX, FAULTS, FIGURES, PROTECTED, VISUAL,
            LOGS / "t1_phase1_fingerprints.json",
        )},
        "phase1_checkpoint_fingerprints_verified": compatibility,
        "protected_file_hashes_verified": len(protected), "physics": physics,
        "new_environment_transitions": 0, "training_runs_verified": len(students),
        "new_training_runs": 13, "unchanged_t2_reuses": 2,
        "healthy_b5_runs_verified": len(receipts), "b4_fault_panels_verified": len(block),
        "b4_modes_per_actor": len(MODES), "healthy_first_seed": FIRST_B5,
        "fault_first_seed": FIRST_B4, "students": students, "actors": actors,
        "fixed_state_full_jacobians_recomputed": len(block),
        "three_seed_healthy_cohorts": len(matrix["model_by_task"]),
        "three_seed_fault_cohorts": len(faults["model_by_fault_class"]),
        "all_ordered_paired_contrasts_verified": len(matrix["paired_contrasts"]) + len(faults["paired_contrasts"]),
        "budget": budget, "figures": figures, "git_artifact_audit": git_artifacts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOGS / "t3_validation.json")
    args = parser.parse_args()
    if not args.output.name.startswith("t3_"):
        parser.error("Validation may write only a new t3_ artifact")
    result = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"Verified {result['training_runs_verified']} students, "
          f"{result['healthy_b5_runs_verified']} B5 actors, "
          f"{result['b4_fault_panels_verified']} B4 panels, 72 unchanged Phase 1 fingerprints.")


if __name__ == "__main__":
    main()
