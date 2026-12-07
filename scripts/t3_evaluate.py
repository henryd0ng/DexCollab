"""Hash-verified T3 paired evaluation, archive reuse and three-training-seed aggregation."""

import argparse
import copy
import fcntl
import hashlib
import json
import os
import time
from contextlib import closing
from functools import partial
from itertools import permutations
from pathlib import Path
from statistics import mean, stdev

import gymnasium as gym
import numpy as np
import torch
from evaluate_theory_guided import (
    EPISODES,
    FIRST_B4,
    FIRST_B5,
    HORIZON,
    MODES,
    WORKERS,
    aggregate_faults,
    compute_counts,
    validate_outcome,
)

from dexcollab.algos.evaluation import evaluate
from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_marl import ShadowHandFault
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.vector import vector_env
from dexcollab.models.monolithic import goal_features
from dexcollab.utils.metrics import profile_compute
from dexcollab.utils.theory import compute_jacobian_coupling

LOGS = Path("results/logs")
TRAINING = LOGS / "t3_training_manifest.json"
MATRIX = LOGS / "t3_matrix.json"
FAULTS = LOGS / "t3_fault_tolerance.json"
SEEDS = (42, 43, 44)
TASKS = ("BlockRotateZ", "EggRotate")
BASELINES = ("monolithic_mlp", "full_graph", "palm_star", "thumb_star", "adjacent_chain", "no_comm")
FAULT_BASELINES = ("monolithic_mlp", "full_graph", "palm_star", "thumb_star")
STUDENT_MODELS = {
    "BlockRotateZ": ("palm_star", "thumb_star", "full_graph"),
    "EggRotate": ("palm_star", "thumb_star"),
}
OUTCOME_KEYS = (
    "first_seed",
    "episodes",
    "successes",
    "success_rate",
    "mean_return",
    "median_final_rotation_error_rad",
    "episode_final_success",
    "elapsed_s",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, document):
    path = Path(path)
    if not path.name.startswith("t3_"):
        raise ValueError("T3 evaluation cannot write an archived output")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_sources():
    paths = {
        "block_training": LOGS / "b3_matrix.json",
        "egg_training": LOGS / "b4_egg_matrix.json",
        "b4": LOGS / "b4_fault_tolerance.json",
        "b5": LOGS / "b5_reevaluation.json",
        "t1": LOGS / "t1_jacobian_topology.json",
        "t2": LOGS / "t2_seed42_gate.json",
    }
    sources = {key: json.loads(path.read_text()) for key, path in paths.items()}
    sources["provenance"] = {
        key: {"path": str(path), "sha256": digest(path)} for key, path in paths.items()
    }
    b4, b5, t2 = (sources[key] for key in ("b4", "b5", "t2"))
    if (
        not all(doc["complete"] for doc in (b4, b5, t2))
        or b4["protocol"]["first_seed"] != FIRST_B4
        or b4["protocol"]["episodes_per_condition"] != EPISODES
        or b4["protocol"]["hz"] != 25
        or b4["protocol"]["horizon"] != HORIZON
        or b5["protocol"]["first_seed"] != FIRST_B5
        or b5["protocol"]["episodes"] != EPISODES
        or t2["protocol"]["healthy_b5"] != {"first_seed": FIRST_B5, "episodes": EPISODES}
        or t2["protocol"]["fault_b4"]["first_seed"] != FIRST_B4
        or t2["protocol"]["fault_b4"]["episodes_per_mode"] != EPISODES
        or tuple(t2["protocol"]["fault_b4"]["fault_modes"]) != MODES
        or t2["protocol"]["control_hz"] != 25
        or t2["protocol"]["horizon"] != HORIZON
    ):
        raise ValueError("Archived evaluation does not match the fixed B4/B5 protocol")
    if t2["protocol"]["sources"]["t1"]["sha256"] != sources["provenance"]["t1"]["sha256"]:
        raise ValueError("T2 Jacobians used a different T1 calibration source")
    return sources


def task_short(task):
    return {"BlockRotateZ": "block", "EggRotate": "egg"}[task]


def definitions(sources, training):
    """All 36 old references plus the 15 authorized (including two reused) students."""
    result = []
    for task in TASKS:
        manifest = sources["block_training" if task == "BlockRotateZ" else "egg_training"]
        rows = [
            row
            for row in manifest["runs"]
            if row["model"] in BASELINES and row["obs_regime"] == "shared" and not row["mask_touch"]
        ]
        if (
            {(r["model"], r["seed"]) for r in rows}
            != {(model, seed) for model in BASELINES for seed in SEEDS}
            or len(rows) != 18
            or any(row["status"] != "complete" for row in rows)
        ):
            raise ValueError("Incomplete or duplicate Phase 1 healthy reference inventory")
        for row in rows:
            result.append(
                {
                    "run_id": f"phase1_{task_short(task)}_{row['model']}_s{row['seed']}",
                    "run_name": row["run_name"],
                    "task": task,
                    "model": row["model"],
                    "policy_id": row["model"],
                    "seed": row["seed"],
                    "distillation": False,
                    "source_stage": "Phase 1",
                    "checkpoint": row["checkpoint"],
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "available": True,
                    "fault_required": task == "BlockRotateZ" and row["model"] in FAULT_BASELINES,
                }
            )
    rows = training["runs"]
    expected = {
        (task, model, seed)
        for task, models in STUDENT_MODELS.items()
        for model in models
        for seed in SEEDS
    }
    if len(rows) != 15 or {(r["task"], r["model"], r["seed"]) for r in rows} != expected:
        raise ValueError("Training manifest differs from the authorized 15-student matrix")
    for row in rows:
        result.append(
            {
                "run_id": row["cell_id"],
                "run_name": row["run_name"],
                "task": row["task"],
                "model": row["model"],
                "policy_id": row["model"] + "+kl",
                "seed": row["seed"],
                "distillation": True,
                "source_stage": row["source_stage"],
                "checkpoint": row["checkpoint"],
                "checkpoint_sha256": row.get("checkpoint_sha256"),
                "available": row["status"] == "complete",
                "teacher_checkpoint": row["teacher_checkpoint"],
                "teacher_sha256": row["teacher_sha256"],
                "fault_required": row["task"] == "BlockRotateZ",
            }
        )
    if len({row["run_id"] for row in result}) != 51:
        raise ValueError("Duplicate comparison run identifier")
    return result


def receipt_path(definition):
    suffix = "_distill" if definition["distillation"] else ""
    return LOGS / (
        f"t3_eval_{task_short(definition['task'])}_{definition['model']}"
        f"{suffix}_s{definition['seed']}.json"
    )


def protocol(sources, task):
    return {
        "task": task,
        "control_hz": 25,
        "horizon": HORIZON,
        "device": "cpu",
        "torch_threads": 1,
        "num_envs": WORKERS,
        "healthy_b5": {"first_seed": FIRST_B5, "episodes": EPISODES},
        "fault_b4": {
            "first_seed": FIRST_B4,
            "episodes_per_mode": EPISODES,
            "fault_modes": list(MODES),
        },
        "success": "Frozen deterministic tanh(mean); official final-step is_success",
        "retention": "Per-training-seed fault success divided by its own paired B4 healthy rate",
        "fault_aggregation": "Equal weight over four non-thumb locks or five tactile fingers",
        "noise": "Original ShadowHandFault native-touch Gaussian before frozen normalization; "
        "reset-seed child RNG paired over policies and sigma",
        "sources": sources["provenance"],
    }


def state_bank(sources, task):
    record = sources["t1"]["tasks"][task]
    banks = []
    for source in record["trajectory_sources"]:
        if digest(source["trajectories"]) != source["trajectories_sha256"]:
            raise ValueError("Changed fixed T1 healthy trajectory source")
        with np.load(source["trajectories"]) as archive:
            banks.append(tuple(archive[k].copy() for k in ("observations", "achieved", "desired")))
    arrays = tuple(np.concatenate([bank[index] for bank in banks]) for index in range(3))
    if len(arrays[0]) != 48 or record["times"] != [0, 25, 50, 75, 99]:
        raise ValueError("Expected 48 paired healthy episodes and five fixed sample times")
    return arrays, record["times"]


def checked_metadata(definition, meta, sources):
    args = meta["args"]
    model = args["model"]
    expected_model = definition["model"]
    aliases = ("palm_star", "jacobian_mst_" + task_short(definition["task"]))
    model_matches = model == expected_model or (expected_model == "palm_star" and model in aliases)
    coefficient = args.get("distill_coef", 0.0)
    if (
        not model_matches
        or args["task"] != definition["task"]
        or args["seed"] != definition["seed"]
        or args.get("obs_regime", "shared") != "shared"
        or args.get("mask_touch", False)
        or args["reward"] != "sparse"
        or args.get("fault_mode", "none") != "none"
        or meta["hz"] != 25
        or meta["horizon"] != HORIZON
        or meta["architecture"].get("msg_spectral_norm", False)
        or bool(coefficient > 0) != definition["distillation"]
    ):
        raise ValueError(f"Checkpoint does not match its declared T3 cell: {definition['run_id']}")
    teacher = None
    if definition["distillation"]:
        expected = [
            row
            for row in sources[
                "block_training" if definition["task"] == "BlockRotateZ" else "egg_training"
            ]["runs"]
            if row["model"] == "monolithic_mlp"
            and row["seed"] == definition["seed"]
            and row["obs_regime"] == "shared"
            and not row["mask_touch"]
        ]
        if len(expected) != 1 or expected[0]["status"] != "complete":
            raise ValueError("Missing same-seed completed teacher")
        teacher_path = args.get("teacher_ckpt")
        if (
            not teacher_path
            or digest(teacher_path) != expected[0]["checkpoint_sha256"]
            or definition["teacher_sha256"] != expected[0]["checkpoint_sha256"]
            or coefficient != 0.1
            or args.get("distill_end_steps") != 500000
            or not args["fixed_budget"]
        ):
            raise ValueError("Changed same-seed teacher or fixed KL protocol")
        teacher = {
            "checkpoint": teacher_path,
            "sha256": digest(teacher_path),
            "seed": definition["seed"],
            "task": definition["task"],
            "training_steps": 1000000,
        }
    return {key: value for key, value in definition.items() if key != "available"} | {
        "checkpoint_model": model,
        "architecture": meta["architecture"],
        "teacher": teacher,
        "actor_training_steps": 1000000,
        "distill_coef": coefficient,
        "distill_end_steps": args.get("distill_end_steps"),
        "control_hz": 25,
    }


def t2_receipt(sources, definition):
    candidates = [
        row
        for row in sources["t2"]["runs"]
        if row["metadata"]["checkpoint_sha256"] == definition["checkpoint_sha256"]
        and row["metadata"]["checkpoint"] == definition["checkpoint"]
    ]
    if len(candidates) > 1:
        raise ValueError("Duplicate T2 checkpoint receipt")
    if candidates:
        row = candidates[0]
        if (
            not row["complete"]
            or row["metadata"]["seed"] != definition["seed"]
            or definition["task"] != "BlockRotateZ"
        ):
            raise ValueError("T2 receipt differs from the requested checkpoint/task")
        return row
    return None


def archived_outcome(sources, definition, panel, mode="none"):
    """Reuse only the same frozen checkpoint and exact paired episode protocol."""
    first_seed = FIRST_B5 if panel == "healthy_b5" else FIRST_B4
    previous = t2_receipt(sources, definition)
    candidates = []
    if previous:
        row = previous[panel] if panel == "healthy_b5" else previous["fault_conditions"].get(mode)
        if row:
            candidates.append((row, sources["provenance"]["t2"]))
    if not definition["distillation"]:
        archive = "b5" if panel == "healthy_b5" else "b4"
        if archive == "b5" or definition["task"] == "BlockRotateZ":
            matches = [
                row
                for row in sources[archive]["runs"]
                if row["checkpoint"] == definition["checkpoint"]
                and (archive == "b5" or row["fault_mode"] == mode)
            ]
            if len(matches) > 1:
                raise ValueError("Duplicate archived evaluation for a frozen checkpoint")
            for row in matches:
                if row["checkpoint_sha256"] != definition["checkpoint_sha256"]:
                    raise ValueError("Archived outcome checkpoint hash differs")
                candidates.append((row, sources["provenance"][archive]))
    if not candidates:
        return None
    for row, _ in candidates:
        validate_outcome(row, first_seed)
    # Repeated archival receipts must agree on scientific outcomes (wall time may differ).
    for row, _ in candidates[1:]:
        if any(row[key] != candidates[0][0][key] for key in OUTCOME_KEYS if key != "elapsed_s"):
            raise ValueError("Conflicting archival outcomes on the same paired protocol")
    row, provenance = candidates[0]
    return {key: copy.deepcopy(row[key]) for key in OUTCOME_KEYS} | {
        "source": {
            **provenance,
            "origin": "verified_archive_reuse",
            "previous_source": row.get("source"),
        },
    }


def validate_jacobian(coupling, actor):
    if coupling["frames"] != 240:
        raise ValueError("Jacobian does not use the fixed 240 paired states")
    for kind in ("private", "touch"):
        for statistic in ("mean", "rms"):
            matrix = np.asarray(coupling[f"{kind}_{statistic}_frobenius"])
            if matrix.shape != (6, 6) or not np.isfinite(matrix).all() or (matrix < 0).any():
                raise ValueError("Invalid six-node coupling matrix")
            if hasattr(actor, "receivers"):
                links = np.eye(6, dtype=int)
                links[actor.receivers.cpu().numpy(), actor.senders.cpu().numpy()] = 1
                reach = np.linalg.matrix_power(links, actor.message_rounds) > 0
                if np.count_nonzero(matrix[~reach]):
                    raise ValueError("A graph-unreachable Jacobian block is nonzero")
    for name in ("other_nodes_mean_frobenius", "other_nodes_rms_frobenius"):
        values = np.asarray(coupling[name])
        if values.shape != (6,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid off-source Jacobian statistics")


def validate_receipt(doc, definition, expected_protocol):
    if doc["protocol"] != expected_protocol:
        raise ValueError("Stored T3 evaluation protocol changed")
    identity = (
        "run_id",
        "task",
        "model",
        "policy_id",
        "seed",
        "distillation",
        "checkpoint",
        "checkpoint_sha256",
        "fault_required",
    )
    if any(doc["metadata"].get(key) != definition.get(key) for key in identity):
        raise ValueError("Stored checkpoint/cell identity differs")
    if "healthy_b5" in doc:
        validate_outcome(doc["healthy_b5"], FIRST_B5)
    if set(doc["fault_conditions"]) - (set(MODES) if definition["fault_required"] else set()):
        raise ValueError("Unexpected fault cases in a stored receipt")
    for outcome in doc["fault_conditions"].values():
        validate_outcome(outcome, FIRST_B4)
    if doc.get("complete"):
        if "healthy_b5" not in doc or "compute" not in doc:
            raise ValueError("Complete receipt lacks healthy outcome or compute accounting")
        if definition["fault_required"]:
            if doc["fault_aggregate"] != aggregate_faults(doc["fault_conditions"]):
                raise ValueError("Inconsistent completed fault panel")
            if "jacobian" not in doc:
                raise ValueError("Complete fault panel lacks the measured Jacobian")


def evaluate_one(definition, sources, banks, profile_devices=()):
    checkpoint = Path(definition["checkpoint"])
    if not definition["available"] or not checkpoint.is_file():
        raise ValueError("Only completed frozen training runs can be evaluated")
    if digest(checkpoint) != definition["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from its training manifest hash")
    expected_protocol = protocol(sources, definition["task"])
    path = receipt_path(definition)
    prior = json.loads(path.read_text()) if path.exists() else None
    if prior:
        validate_receipt(prior, definition, expected_protocol)
        if prior.get("complete") and all(
            device in prior.get("profiles", {}) for device in profile_devices
        ):
            return prior
    policy, meta = load_actor_checkpoint(checkpoint, expected_progress=(1000000, 123800))
    details = checked_metadata(definition, meta, sources)
    doc = prior or {
        "protocol": expected_protocol,
        "metadata": details,
        "fault_conditions": {},
        "complete": False,
        "evaluation_code_sha256": digest(__file__),
    }
    if doc["metadata"] != details:
        raise ValueError("Stored cell metadata changed")
    panels = [("healthy_b5", "none")]
    if definition["fault_required"]:
        panels += [("fault_b4", mode) for mode in MODES]
    for panel, mode in panels:
        target, key = (doc, panel) if panel == "healthy_b5" else (doc["fault_conditions"], mode)
        if key not in target:
            outcome = archived_outcome(sources, definition, panel, mode)
            if outcome is not None:
                target[key] = outcome
    pending = ([("healthy_b5", "none")] if "healthy_b5" not in doc else []) + [
        ("fault_b4", mode)
        for mode in MODES
        if definition["fault_required"] and mode not in doc["fault_conditions"]
    ]
    spec = ShadowHandSpec.load()
    env_id = spec.env_ids[definition["task"]]["sparse"]
    if pending:
        with gym.make(env_id) as native:
            native.reset(seed=FIRST_B5)
            spec.verify_live(native)
            if native.unwrapped.dt != 0.04 or native.spec.max_episode_steps != HORIZON:
                raise ValueError("Official physics or horizon changed")
        wrapper = partial(ShadowHandFault, hand_spec=spec, evaluation=True)
        with closing(vector_env(env_id, WORKERS, wrapper=wrapper)) as env:
            for panel, mode in pending:
                env.call("set_fault_mode", mode)
                first_seed = FIRST_B5 if panel == "healthy_b5" else FIRST_B4
                started = time.monotonic()
                outcome = {
                    **evaluate(env, policy, HORIZON, EPISODES, first_seed),
                    "elapsed_s": time.monotonic() - started,
                    "source": "new_t3_frozen_evaluation",
                }
                validate_outcome(outcome, first_seed)
                if panel == "healthy_b5":
                    doc[panel] = outcome
                else:
                    doc["fault_conditions"][mode] = outcome
                save(path, doc)
                print(
                    f"{definition['run_id']} {panel}/{mode}: {outcome['successes']}/100", flush=True
                )
    if definition["fault_required"]:
        doc["fault_aggregate"] = aggregate_faults(doc["fault_conditions"])
        if "jacobian" not in doc:
            old = t2_receipt(sources, definition)
            if old:
                doc["jacobian"] = copy.deepcopy(old["jacobian"])
                doc["jacobian_source"] = sources["provenance"]["t2"]
            else:
                bank, times = banks[definition["task"]]
                doc["jacobian"] = compute_jacobian_coupling(policy, spec, *bank, times=times)
                doc["jacobian_source"] = {
                    "origin": "new_t3_autodiff",
                    "state_bank": sources["provenance"]["t1"],
                }
        validate_jacobian(doc["jacobian"], policy.actor)
        doc["jacobian"]["mean_off_source_private_norm"] = mean(
            doc["jacobian"]["other_nodes_mean_frobenius"]
        )
        doc["jacobian"]["rms_off_source_private_norm"] = float(
            np.sqrt(np.mean(np.square(doc["jacobian"]["other_nodes_rms_frobenius"])))
        )
    doc["compute"] = compute_counts(policy.actor)
    doc["compute"]["dense_flop_convention"] = (
        "Two FLOPs per dense multiply-add; routing and activations excluded from dense FLOPs. "
        "Actor-only eager latency includes in-actor operations, excludes environment and "
        "observation preprocessing. All T3 actors have spectral constraint disabled."
    )
    if definition["distillation"]:
        edges = 15 if definition["model"] == "full_graph" else 5
        if (
            doc["compute"]["undirected_edges"] != edges
            or doc["compute"]["communication_scalars"] != 2 * edges * 16
        ):
            raise ValueError("Distilled actor violates its declared graph/bandwidth budget")
    doc.setdefault("profiles", {})
    for device in profile_devices:
        if device in doc["profiles"]:
            continue
        profiled, _ = load_actor_checkpoint(checkpoint, device=device)
        bank, _ = banks[definition["task"]]
        raw = tuple(torch.as_tensor(x[0, :1], device=device).float() for x in bank)
        example = profiled.actor_state(profiled.normalizer(goal_features(*raw)))
        doc["profiles"][device] = profile_compute(profiled.actor, example, repeats=300)
    outcomes = [doc["healthy_b5"], *doc["fault_conditions"].values()]
    doc["new_evaluation_steps"] = HORIZON * sum(
        row["episodes"] for row in outcomes if row["source"] == "new_t3_frozen_evaluation"
    )
    doc["reused_evaluation_steps"] = HORIZON * sum(
        row["episodes"] for row in outcomes if row["source"] != "new_t3_frozen_evaluation"
    )
    doc["complete"] = True
    validate_receipt(doc, definition, expected_protocol)
    save(path, doc)
    return doc


def statistics(values):
    """Independent training seeds are the units; sample SD uses n-1, never SEM."""
    values = [float(value) for value in values]
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("Three finite paired training-seed values required")
    return {"values": values, "mean": mean(values), "sd": stdev(values), "n": len(values)}


def cohort_rows(runs):
    groups = {}
    for run in runs:
        meta = run["metadata"]
        groups.setdefault((meta["task"], meta["policy_id"]), []).append(run)
    result = []
    for (task, policy_id), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["metadata"]["seed"])
        if [row["metadata"]["seed"] for row in rows] != list(SEEDS):
            continue
        base = rows[0]
        if any(row["compute"] != base["compute"] for row in rows):
            raise ValueError("A three-seed cohort changes architecture/compute budget")
        result.append(
            {
                "task": task,
                "model": base["metadata"]["model"],
                "distillation": base["metadata"]["distillation"],
                "policy_id": policy_id,
                "seeds": list(SEEDS),
                "run_ids": [r["metadata"]["run_id"] for r in rows],
                "success_rate": statistics([r["healthy_b5"]["success_rate"] for r in rows]),
                "compute": base["compute"],
                "profiles": {
                    device: statistics([r["profiles"][device]["mean_forward_ms"] for r in rows])
                    for device in ("cpu", "cuda")
                    if all(device in r.get("profiles", {}) for r in rows)
                },
            }
        )
    return result


def fault_cohorts(runs):
    groups = {}
    for row in runs:
        groups.setdefault(row["metadata"]["policy_id"], []).append(row)
    faults, jacobians = [], []
    for policy_id, rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["metadata"]["seed"])
        if [row["metadata"]["seed"] for row in rows] != list(SEEDS):
            continue
        base = {
            "task": "BlockRotateZ",
            "policy_id": policy_id,
            "model": rows[0]["metadata"]["model"],
            "distillation": rows[0]["metadata"]["distillation"],
            "seeds": list(SEEDS),
        }
        for kind in rows[0]["fault_aggregate"]:
            ratios = [row["fault_aggregate"][kind]["retention_ratio"] for row in rows]
            faults.append(
                {
                    **base,
                    "fault_class": kind,
                    "success_rate": statistics(
                        [row["fault_aggregate"][kind]["success_rate"] for row in rows]
                    ),
                    "retention_ratio": statistics(ratios) if None not in ratios else None,
                }
            )
        jac = {**base}
        for key in ("mean_off_source_private_norm", "rms_off_source_private_norm"):
            jac[key] = statistics([row["jacobian"][key] for row in rows])
        for key in (
            "private_mean_frobenius",
            "private_rms_frobenius",
            "touch_mean_frobenius",
            "touch_rms_frobenius",
        ):
            values = np.asarray([row["jacobian"][key] for row in rows])
            jac[key] = {
                "per_seed": values.tolist(),
                "mean": values.mean(axis=0).tolist(),
                "sd": values.std(axis=0, ddof=1).tolist(),
            }
        jacobians.append(jac)
    return faults, jacobians


def paired_contrasts(cohorts, *, faults=False):
    groups = {}
    for row in cohorts:
        key = (row["task"], row.get("fault_class", "healthy_b5"))
        groups.setdefault(key, []).append(row)
    result = []
    for (task, condition), rows in sorted(groups.items()):
        for actor, reference in permutations(rows, 2):
            record = {
                "task": task,
                "condition": condition,
                "actor": actor["policy_id"],
                "reference": reference["policy_id"],
                "seeds": list(SEEDS),
                "units": "fractional success/retention; multiply by 100 for percentage points",
            }
            for metric in ("success_rate", "retention_ratio") if faults else ("success_rate",):
                if actor[metric] is None or reference[metric] is None:
                    record[metric] = None
                else:
                    record[metric] = statistics(
                        np.asarray(actor[metric]["values"])
                        - np.asarray(reference[metric]["values"])
                    )
            result.append(record)
    return result


def summarize(sources, training, all_definitions):
    runs, missing = [], []
    for definition in all_definitions:
        path = receipt_path(definition)
        if not path.exists():
            missing.append(definition["run_id"])
            continue
        row = json.loads(path.read_text())
        if not definition["available"]:
            raise ValueError("An evaluation receipt exists for unfinished training")
        if digest(definition["checkpoint"]) != definition["checkpoint_sha256"]:
            raise ValueError("Evaluated checkpoint changed")
        validate_receipt(row, definition, protocol(sources, definition["task"]))
        if not row["complete"]:
            missing.append(definition["run_id"])
            continue
        runs.append(row)
    cohorts = cohort_rows(runs)
    matrix_view = [
        {
            key: row[key]
            for key in (
                "protocol",
                "metadata",
                "healthy_b5",
                "compute",
                "profiles",
                "new_evaluation_steps",
                "reused_evaluation_steps",
            )
        }
        for row in runs
    ]
    matrix = {
        "complete": len(runs) == 51,
        "expected_runs": 51,
        "missing_runs": missing,
        "sources": sources["provenance"],
        "training_manifest": str(TRAINING),
        "training_manifest_sha256": training.get("_read_sha256", digest(TRAINING)),
        "aggregation": "Equal weight over seeds42/43/44; sample SD (ddof=1), not SEM",
        "runs": matrix_view,
        "model_by_task": cohorts,
        "paired_contrasts": paired_contrasts(cohorts),
        "evaluation_budget": {
            "new_healthy_b5_steps": HORIZON
            * sum(
                row["healthy_b5"]["episodes"]
                for row in runs
                if row["healthy_b5"]["source"] == "new_t3_frozen_evaluation"
            ),
            "reused_healthy_b5_steps": HORIZON
            * sum(
                row["healthy_b5"]["episodes"]
                for row in runs
                if row["healthy_b5"]["source"] != "new_t3_frozen_evaluation"
            ),
            "new_all_frozen_steps": sum(row["new_evaluation_steps"] for row in runs),
            "reused_all_frozen_steps": sum(row["reused_evaluation_steps"] for row in runs),
        },
        "training_budget": {
            "new_t3_student_steps": sum(
                row.get("steps", 0) for row in training["runs"] if not row["reused_training"]
            ),
            "reused_t2_student_steps": sum(
                row.get("steps", 0) for row in training["runs"] if row["reused_training"]
            ),
            "new_t3_internal_eval_steps": sum(
                row.get("eval_steps", 0) for row in training["runs"] if not row["reused_training"]
            ),
            "reused_t2_internal_eval_steps": sum(
                row.get("eval_steps", 0) for row in training["runs"] if row["reused_training"]
            ),
            "unique_existing_teacher_steps": sum(
                {
                    row["teacher_sha256"]: row["teacher_training_steps"] for row in training["runs"]
                }.values()
            ),
            "teacher_budget_note": "Six existing same-task/same-seed 1M teachers reused; "
            "also the T1 topology-design teachers. Never count anew "
            "per student or add overlapping graph-design cost twice.",
        },
    }
    block = [row for row in runs if row["metadata"]["fault_required"]]
    expected_fault = [row for row in all_definitions if row["fault_required"]]
    fault_rows, jacobians = fault_cohorts(block)
    fault_doc = {
        "complete": len(block) == len(expected_fault) == 21,
        "expected_runs": 21,
        "missing_runs": [
            row["run_id"]
            for row in expected_fault
            if row["run_id"] not in {r["metadata"]["run_id"] for r in block}
        ],
        "protocol": protocol(sources, "BlockRotateZ"),
        "runs": block,
        "model_by_fault_class": fault_rows,
        "jacobian_by_model": jacobians,
        "paired_contrasts": paired_contrasts(fault_rows, faults=True),
        "new_fault_evaluation_steps": HORIZON
        * sum(
            outcome["episodes"]
            for row in block
            for outcome in row["fault_conditions"].values()
            if outcome["source"] == "new_t3_frozen_evaluation"
        ),
        "reused_fault_evaluation_steps": HORIZON
        * sum(
            outcome["episodes"]
            for row in block
            for outcome in row["fault_conditions"].values()
            if outcome["source"] != "new_t3_frozen_evaluation"
        ),
    }
    save(MATRIX, matrix)
    save(FAULTS, fault_doc)
    return matrix, fault_doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--available", action="store_true")
    selector.add_argument("--all", action="store_true")
    selector.add_argument("--baselines", action="store_true")
    selector.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--run-id", help="Evaluate one logical run_id or actual training run_name")
    parser.add_argument("--profile-device", choices=("cpu", "cuda", "both"))
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args()
    if args.skip_profile and args.profile_device:
        parser.error("--skip-profile and --profile-device are mutually exclusive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    with (LOGS / "t3_evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = read_sources()
        training_bytes = TRAINING.read_bytes()
        training = json.loads(training_bytes)
        training["_read_sha256"] = hashlib.sha256(training_bytes).hexdigest()
        items = definitions(sources, training)
        if args.all and not all(row["available"] for row in items):
            raise ValueError("--all requires every authorized training run to be complete")
        chosen = [row for row in items if row["available"]]
        if args.baselines:
            chosen = [row for row in chosen if not row["distillation"]]
        if args.run_id:
            chosen = [row for row in chosen if args.run_id in (row["run_id"], row["run_name"])]
            if len(chosen) != 1:
                raise ValueError("Requested completed run not uniquely found")
        devices = (
            ("cpu", "cuda")
            if args.profile_device == "both"
            else ((args.profile_device,) if args.profile_device else ())
        )
        if not args.summarize_only:
            banks = {task: state_bank(sources, task) for task in TASKS}
            for row in chosen:
                evaluate_one(row, sources, banks, devices)
                matrix, faults = summarize(sources, training, items)
                print(
                    f"T3 progress: {len(matrix['runs'])}/51 healthy, "
                    f"{len(faults['runs'])}/21 complete fault panels",
                    flush=True,
                )
        matrix, faults = summarize(sources, training, items)
        print(f"T3 complete: healthy={matrix['complete']}, faults={faults['complete']}", flush=True)


if __name__ == "__main__":
    main()
