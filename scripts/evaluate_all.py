"""Re-evaluate completed Route B checkpoints on fresh paired native episodes, then render the report."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import torch
from run_topology_matrix import protocol, reconcile, write_json
from summarize_matrix import check_score

from dexcollab.algos.evaluation import evaluate
from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.vector import vector_env

LOGS = Path("results/logs")
OUTPUT = LOGS / "b5_reevaluation.json"
FIRST_SEED = 420_000_000
WORKERS = 10
B2 = ("b2_dense_s42", "b2_sparse_s42", "b2_sparse_s43")


def inventory():
    """Index only completed final runs from the three authorized milestones."""
    rows = []
    for name in B2:
        sha, origin = None, "Computed at B5; B2 did not archive a digest for this dense pilot"
        if "sparse" in name:
            evidence = LOGS / f"b2_checkpoint_eval_{name.rsplit('_', 1)[1]}.json"
            old = json.loads(evidence.read_text())
            if Path(old["checkpoint"]).stem != name:
                raise ValueError(f"Wrong checkpoint in {evidence}")
            sha, origin = old["checkpoint_sha256"], str(evidence)
        rows.append(
            {
                "milestone": "B2",
                "run_name": name,
                "log": str(LOGS / f"{name}.jsonl"),
                "checkpoint": f"results/checkpoints/{name}.pt",
                "expected_sha": sha,
                "hash_source": origin,
            }
        )
    for milestone, task, basename in (
        ("B3", "BlockRotateZ", "b3_matrix.json"),
        ("B4", "EggRotate", "b4_egg_matrix.json"),
    ):
        path = LOGS / basename
        matrix = json.loads(path.read_text())
        design = protocol(task)
        if any(matrix[k] != design[k] for k in ("task", "protocol", "seeds", "steps_per_run")):
            raise ValueError(f"Experimental design changed in {path}")
        if [r["cell"] for r in matrix["runs"]] != [r["cell"] for r in design["runs"]]:
            raise ValueError(f"Unexpected matrix cells in {path}")
        for run in matrix["runs"]:
            verified = run.copy()
            if run["status"] != "complete" or not reconcile(verified, matrix):
                raise ValueError(f"Missing final artifacts for {run['cell']}")
            for field in ("trajectories_sha256", "checkpoint_sha256"):
                if run[field] != verified[field]:
                    raise ValueError(f"Artifact digest mismatch for {run['cell']}")
            rows.append(
                {
                    "milestone": milestone,
                    "run_name": run["run_name"],
                    "log": run["log"],
                    "checkpoint": run["checkpoint"],
                    "expected_sha": run["checkpoint_sha256"],
                    "hash_source": str(path),
                }
            )
    if len({r["run_name"] for r in rows}) != len(rows):
        raise ValueError("Duplicate completed run names")
    return rows


def read_policy(run, episodes, first_seed):
    records = [json.loads(line) for line in Path(run["log"]).read_text().splitlines()]
    start, end = records[0], records[-1]
    args = start["args"]
    if (
        start["event"] != "config"
        or end["event"] != "holdout"
        or args["run_name"] != run["run_name"]
    ):
        raise ValueError(f"Missing final checkpoint or unexpected run name in {run['log']}")
    for rec in records:
        if "first_seed" in rec and max(rec["first_seed"], first_seed) < min(
            rec["first_seed"] + rec["episodes"], first_seed + episodes
        ):
            raise ValueError("Evaluation seeds overlap the earlier training evaluation")
    with Path(run["checkpoint"]).open("rb") as stream:
        sha = hashlib.sha256()
        while block := stream.read(1 << 20):
            sha.update(block)
        sha = sha.hexdigest()
        if run["expected_sha"] is not None and run["expected_sha"] != sha:
            raise ValueError(f"Wrong digest for {run['run_name']}")
        stream.seek(0)
        policy, meta = load_actor_checkpoint(
            stream, expected_progress=(end["steps"], end["updates"])
        )
    # The B2 sparse seed-42 pilot continued to a longer budget. The resume event records it.
    config = {**start, "args": args.copy()}
    resumes = [r for r in records if r["event"] == "resume"]
    if resumes:
        config["args"].update(steps=resumes[-1]["new_budget"], resume=True)
    if meta != config:
        raise ValueError(f"Checkpoint configuration differs from training log {run['log']}")
    row = {
        **{k: v for k, v in run.items() if k != "expected_sha"},
        "env_id": start["env_id"],
        "task": args["task"],
        "reward": args["reward"],
        "seed": args["seed"],
        "steps": end["steps"],
        "updates": end["updates"],
        "model": "monolithic_mlp" if args["model"] == "monolithic" else args["model"],
        "obs_regime": args.get("obs_regime", "shared"),
        "mask_touch": args.get("mask_touch", False),
        "checkpoint_sha256": sha,
        "horizon": start["horizon"],
        "hz": start["hz"],
    }
    return policy, row


def reevaluate(episodes, first_seed, output):
    runs = inventory()
    settings = {
        "first_seed": first_seed,
        "episodes": episodes,
        "num_envs": WORKERS,
        "device": "cpu",
        "success": "Official final-step is_success under frozen deterministic mean action",
        "versions": {k: version(k) for k in ("gymnasium", "gymnasium-robotics", "mujoco", "torch")},
    }
    doc = (
        json.loads(output.read_text())
        if output.exists()
        else {"protocol": settings, "complete": False, "runs": []}
    )
    if doc["protocol"] != settings:
        raise ValueError(f"Incompatible existing {output}")
    prior = {r["run_name"]: r for r in doc["runs"]}
    names = {r["run_name"] for r in runs}
    if not prior.keys() <= names or len(prior) != len(doc["runs"]):
        raise ValueError("Unknown or duplicate reevaluated run")
    spec = ShadowHandSpec.load()
    torch.set_num_threads(1)
    # Group by native environment so each pool lives only as long as its geometry and reward.
    grouped = {}
    for run in runs:
        policy, row = read_policy(run, episodes, first_seed)
        env_id = spec.env_ids[row["task"]][row["reward"]]
        if env_id != row["env_id"]:
            raise ValueError(f"Unexpected official task ID {row['env_id']}")
        if row["run_name"] in prior:
            prev = prior[row["run_name"]]
            check_score(prev, episodes)
            if prev["first_seed"] != first_seed or any(prev[k] != v for k, v in row.items()):
                raise ValueError(f"Stale evaluation record for {row['run_name']}")
        else:
            grouped.setdefault(env_id, []).append((row, policy))
    print(
        f"Verified {len(prior)}/{len(runs)} saved evaluations; "
        f"{len(runs) - len(prior)} policies to score from episode seed {first_seed}.",
        flush=True,
    )
    for env_id, policies in grouped.items():
        with gym.make(env_id) as native:
            native.reset(seed=first_seed)
            spec.verify_live(native)
            horizon = native.spec.max_episode_steps
            hz = 1 / native.unwrapped.dt
        with closing(vector_env(env_id, WORKERS)) as env:
            for row, policy in policies:
                if (horizon, hz) != (row["horizon"], row["hz"]) or hz != 25:
                    raise ValueError("Native environment and checkpoint control settings differ")
                start = time.monotonic()
                result = evaluate(env, policy, horizon, episodes, first_seed)
                check_score(result, episodes)
                doc["runs"].append(dict(**row, **result, elapsed_s=time.monotonic() - start))
                write_json(output, doc)
                print(
                    f"{row['run_name']} {result['successes']}/{episodes} ({len(doc['runs'])}/{len(runs)})",
                    flush=True,
                )
    if {r["run_name"] for r in doc["runs"]} != names:
        raise RuntimeError("Missing final reevaluations")
    doc["complete"] = True
    write_json(output, doc)


def select_output(canonical, fresh):
    if not canonical.exists():
        return canonical, FIRST_SEED
    doc = json.loads(canonical.read_text())
    protocol = doc["protocol"]
    if not fresh or not doc["complete"]:
        return canonical, protocol["first_seed"]
    first_seed = protocol["first_seed"] + protocol["episodes"]
    archive_dir = canonical.parent / "b5_reevaluation_runs"
    archive_dir.mkdir(exist_ok=True)
    return archive_dir / f"in_progress_{first_seed}.json", first_seed


def publish_pass(staged, canonical):
    # Link the original bytes before atomic replacement. A retry after a crash
    # between archiving and replacement verifies the existing link's contents.
    previous = canonical.read_bytes()
    digest = hashlib.sha256(previous).hexdigest()
    archived = staged.parent / f"previous_{digest}.json"
    if archived.exists():
        if archived.read_bytes() != previous:
            raise ValueError(f"Inconsistent archive at {archived}")
    else:
        os.link(canonical, archived)
    os.replace(staged, canonical)
    print(f"Saved previous evaluation to {archived}; published {canonical}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Evaluate new paired reset seeds, resuming an interrupted fresh pass; archive the prior report once complete",
    )
    parser.add_argument(
        "--evaluation-only",
        action="store_true",
        help="Run the evaluation without rendering the report",
    )
    args = parser.parse_args()
    if args.episodes < 100 or args.episodes % WORKERS:
        parser.error(f"Use at least 100 episodes, in groups of {WORKERS}")
    with OUTPUT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path, first_seed = select_output(OUTPUT, args.fresh)
        reevaluate(args.episodes, first_seed, path)
        if path != OUTPUT:
            publish_pass(path, OUTPUT)
        if not args.evaluation_only:
            subprocess.run(["uv", "run", "python", "scripts/render_summary.py"], check=True)


if __name__ == "__main__":
    main()
