"""Evaluate every healthy and single-finger deployment condition on paired Block episodes."""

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
from statistics import mean, stdev

import gymnasium as gym
import torch

from dexcollab.algos.evaluation import evaluate
from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_marl import ShadowHandFault
from dexcollab.envs.shadow_hand_spec import AGENTS, ShadowHandSpec
from dexcollab.envs.vector import vector_env

MODELS = ("monolithic_mlp", "full_graph", "palm_star", "thumb_star", "adjacent_chain", "no_comm")
SEEDS = (42, 43, 44)
MODES = (
    "none",
    *(f"lock_finger:{n}" for n in ("ff", "mf", "rf", "lf")),
    *(f"touch_noise:{n}:{s}" for n in AGENTS[:-1] for s in (0.5, 1.0, 2.0)),
    *(f"touch_dropout:{n}" for n in AGENTS[:-1]),
)
FIRST_SEED = 240_000_000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, doc):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def selected_runs(manifest):
    if manifest["task"] != "BlockRotateZ" or any(
        r["status"] != "complete" for r in manifest["runs"]
    ):
        raise ValueError("Fault evaluation requires the completed B3 Block matrix")
    runs = [r for r in manifest["runs"] if r["obs_regime"] == "shared" and not r["mask_touch"]]
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if len(runs) != len(expected) or {(r["model"], r["seed"]) for r in runs} != expected:
        raise ValueError("Expected one unmasked Regime S checkpoint per model and seed")
    return runs


def validate_record(row, healthy, run, episodes):
    outcomes = row["episode_final_success"]
    ratio = row["successes"] / healthy["successes"] if healthy["successes"] else None
    if (
        row["checkpoint"] != run["checkpoint"]
        or row["checkpoint_sha256"] != run["checkpoint_sha256"]
        or row["episodes"] != episodes
        or row["first_seed"] != FIRST_SEED
        or len(outcomes) != episodes
        or any(value not in (0, 1) for value in outcomes)
        or row["successes"] != sum(outcomes)
        or row["success_rate"] != sum(outcomes) / episodes
        or row["healthy_success_rate"] != healthy["success_rate"]
        or row["retention_ratio"] != ratio
        or row["elapsed_s"] <= 0
        or not all(
            math.isfinite(row[k])
            for k in ("elapsed_s", "mean_return", "median_final_rotation_error_rad")
        )
    ):
        raise ValueError(
            f"Inconsistent fault evaluation for {row['model']}/{row['seed']}/{row['fault_mode']}"
        )


def aggregate(seen):
    """Equal weight per affected digit within seed, then equal weight per training seed."""
    groups = {}
    for mode in MODES:
        kind, *parts = mode.split(":")
        group = f"touch_noise:{parts[1]}" if kind == "touch_noise" else kind
        groups.setdefault(group, []).append(mode)

    rows = []
    mono = {}
    for model in MODELS:
        for group, modes in groups.items():
            result = {
                "model": model,
                "fault_class": group,
                "fault_modes": modes,
                "seeds": list(SEEDS),
            }
            for metric in ("success_rate", "retention_ratio"):
                values = [[seen[model, seed, mode][metric] for mode in modes] for seed in SEEDS]
                per_seed = [mean(v) if None not in v else None for v in values]
                if model == "monolithic_mlp":
                    mono[group, metric] = per_seed
                reference = mono[group, metric]
                delta = [
                    a - b if a is not None and b is not None else None
                    for a, b in zip(per_seed, reference, strict=True)
                ]
                result[metric] = {
                    "per_seed": per_seed,
                    "mean": mean(per_seed) if None not in per_seed else None,
                    "sd": stdev(per_seed) if None not in per_seed else None,
                    "delta_vs_monolithic_per_seed": delta,
                    "delta_vs_monolithic_mean": mean(delta) if None not in delta else None,
                }
            rows.append(result)
    return rows


def evaluate_faults(args):
    manifest = json.loads(args.manifest.read_text())
    runs = selected_runs(manifest)
    spec = ShadowHandSpec.load()
    env_id = spec.env_ids["BlockRotateZ"]["sparse"]
    with gym.make(env_id) as native:
        native.reset(seed=FIRST_SEED)
        spec.verify_live(native)
        horizon = native.spec.max_episode_steps
        hz = 1 / native.unwrapped.dt
    protocol = {
        "env_id": env_id,
        "hz": hz,
        "horizon": horizon,
        "models": list(MODELS),
        "training_seeds": list(SEEDS),
        "fault_modes": list(MODES),
        "first_seed": FIRST_SEED,
        "episodes_per_condition": args.episodes,
        "num_envs": args.num_envs,
        "device": "cpu",
        "manifest_sha256": digest(args.manifest),
        "noise": "Gaussian increments to the selected native touch measurements before frozen normalization; per-episode RNG is a child of the reset seed and paired across models and sigmas.",
        "retention": "fault success rate divided by paired healthy success rate of the same frozen checkpoint; undefined if healthy successes = 0.",
        "success": "Deterministic mean action, final-step official is_success at step 100.",
    }
    doc = {"protocol": protocol, "runs": [], "complete": False}
    if args.output.exists():
        doc = json.loads(args.output.read_text())
        if doc["protocol"] != protocol:
            raise ValueError(f"Existing {args.output} uses a different protocol")
    seen = {(r["model"], r["seed"], r["fault_mode"]): r for r in doc["runs"]}
    expected = {(r["model"], r["seed"], mode) for r in runs for mode in MODES}
    if len(seen) != len(doc["runs"]) or (seen.keys() - expected):
        raise ValueError("Unexpected or duplicate prior fault evaluation")
    torch.set_num_threads(1)
    fault_env = partial(ShadowHandFault, hand_spec=spec, evaluation=True)
    with closing(vector_env(env_id, args.num_envs, wrapper=fault_env)) as env:
        for run in runs:
            sha = digest(run["checkpoint"])
            if sha != run["checkpoint_sha256"]:
                raise ValueError(f"Changed checkpoint {run['checkpoint']}")
            model, seed = run["model"], run["seed"]
            policy, meta = load_actor_checkpoint(run["checkpoint"])
            args_stored = meta["args"]
            if (
                meta["env_id"] != env_id
                or meta["hz"] != hz
                or args_stored["model"] != model
                or args_stored["seed"] != seed
                or args_stored["obs_regime"] != "shared"
                or args_stored["mask_touch"]
            ):
                raise ValueError(f"Checkpoint metadata mismatch for {run['run_name']}")
            for mode in MODES:
                key = (model, seed, mode)
                if key in seen:
                    validate_record(seen[key], seen[model, seed, "none"], run, args.episodes)
                    continue
                env.call("set_fault_mode", mode)
                start = time.monotonic()
                result = evaluate(env, policy, horizon, args.episodes, FIRST_SEED)
                healthy = result if mode == "none" else seen[model, seed, "none"]
                row = dict(
                    model=model,
                    seed=seed,
                    fault_mode=mode,
                    checkpoint=run["checkpoint"],
                    checkpoint_sha256=sha,
                    **result,
                    elapsed_s=time.monotonic() - start,
                    healthy_success_rate=healthy["success_rate"],
                    retention_ratio=result["successes"] / healthy["successes"]
                    if healthy["successes"]
                    else None,
                )
                validate_record(row, healthy, run, args.episodes)
                doc["runs"].append(row)
                seen[key] = row
                save(args.output, doc)
            print(
                f"Completed {model} seed {seed} ({len(seen)}/{len(expected)} conditions)",
                flush=True,
            )

    if seen.keys() != expected:
        raise RuntimeError("Incomplete fault matrix")
    doc["model_by_fault_class"] = aggregate(seen)
    doc["complete"] = True
    save(args.output, doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/logs/b3_matrix.json"))
    parser.add_argument("--output", type=Path, default=Path("results/logs/b4_fault_tolerance.json"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=10)
    args = parser.parse_args()
    if args.episodes < 100 or args.num_envs < 1 or args.episodes % args.num_envs:
        parser.error("Use at least 100 paired episodes divisible by the positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate_faults(args)


if __name__ == "__main__":
    main()
