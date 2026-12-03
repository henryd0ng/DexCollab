"""Train each preregistered matrix cell at a fixed budget and index the real artifacts."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import yaml

LOGS = Path("results/logs")
CHECKPOINTS = Path("results/checkpoints")
TASK_PREFIX = {"BlockRotateZ": "b3_block", "EggRotate": "b4_egg"}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def run_paths(name):
    return {
        "run_name": name,
        "log": str(LOGS / f"{name}.jsonl"),
        "checkpoint": str(CHECKPOINTS / f"{name}.pt"),
        "trajectories": str(CHECKPOINTS / f"{name}.trajectories.npz"),
    }


def protocol(task):
    config = yaml.safe_load(Path("configs/exp_route_b.yaml").read_text())
    matrix, training = config["matrix"], config["training"]
    regimes = matrix["regimes_primary"] if task == "BlockRotateZ" else matrix["regimes_secondary"]
    conditions = [(regime, False) for regime in regimes]
    if task == "BlockRotateZ":
        conditions.extend((regime, True) for regime in matrix["touch_ablation_regimes"])
    runs = []
    for seed in config["seeds_final"]:
        for regime, mask in conditions:
            for model in matrix["models"]:
                if regime == "hub_only" and model == "monolithic_mlp":
                    continue
                cell = (
                    f"{TASK_PREFIX[task]}_{regime}_{'masked' if mask else 'touch'}_{model}_s{seed}"
                )
                runs.append(
                    {
                        "cell": cell,
                        "model": model,
                        "obs_regime": regime,
                        "mask_touch": mask,
                        "seed": seed,
                        **run_paths(cell),
                        "status": "pending",
                    }
                )
    return {
        "task": task,
        "seeds": config["seeds_final"],
        "steps_per_run": training["total_env_steps"],
        "protocol": {
            "reward": matrix["reward"],
            "frequency_hz": 25,
            "horizon": 100,
            "early_stopping": matrix["early_stopping"],
            "num_envs": training["num_envs"],
            "batch_size": config["algo"]["batch_size"],
            "utd": config["algo"]["updates_per_step"],
            "eval_interval": training["eval_interval_steps"],
            "eval_episodes": training["eval_episodes"],
            "final_episodes": training["final_eval_episodes"],
            "algo": config["algo"],
            "models": config["models"],
        },
        "runs": runs,
    }


def reconcile(run, matrix):
    """A completed cell must have the exact requested data, weight hash and final budget."""
    path = Path(run["log"])
    if not path.is_file():
        return False
    lines = path.read_text().splitlines()
    if not lines:
        return False
    try:
        meta, last = json.loads(lines[0]), json.loads(lines[-1])
    except json.JSONDecodeError:
        return False
    p = matrix["protocol"]
    if meta.get("event") != "config":
        raise ValueError(f"Missing configuration in {path}")
    args = meta["args"]
    expected = {
        "model": run["model"],
        "obs_regime": run["obs_regime"],
        "mask_touch": run["mask_touch"],
        "seed": run["seed"],
        "steps": matrix["steps_per_run"],
        "fixed_budget": True,
        "task": matrix["task"],
        "reward": p["reward"],
        "num_envs": p["num_envs"],
        "batch_size": p["batch_size"],
        "utd": p["utd"],
        "eval_interval": p["eval_interval"],
        "eval_episodes": p["eval_episodes"],
        "final_episodes": p["final_episodes"],
    }
    if any(args.get(k) != v for k, v in expected.items()) or (meta["hz"], meta["horizon"]) != (
        25,
        100,
    ):
        raise ValueError(f"Protocol mismatch in {path}")
    if (
        meta["algo"] != p["algo"]
        or meta["architecture"]
        != p["models"]["monolithic_mlp" if run["model"] == "monolithic_mlp" else "graph_policy"]
    ):
        raise ValueError(f"Optimizer or architecture mismatch in {path}")
    if last["event"] != "holdout" or last["steps"] != matrix["steps_per_run"]:
        return False
    if (
        last["episodes"] != p["final_episodes"]
        or len(last["episode_final_success"]) != last["episodes"]
    ):
        raise ValueError(f"Invalid final evaluation in {path}")
    successes = last["episode_final_success"]
    if (
        any(value not in (0, 1) for value in successes)
        or sum(successes) != last["successes"]
        or sum(successes) / len(successes) != last["success_rate"]
    ):
        raise ValueError(f"Inconsistent holdout scores in {path}")
    checkpoint = Path(run["checkpoint"])
    if not checkpoint.is_file() or not Path(run["trajectories"]).is_file():
        return False
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != last["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint fingerprint mismatch for {path}")
    run.update(
        status="complete",
        trajectories_sha256=hashlib.sha256(Path(run["trajectories"]).read_bytes()).hexdigest(),
        checkpoint_sha256=digest,
        success_rate=last["success_rate"],
        updates=last["updates"],
        eval_steps=last["eval_steps"],
        elapsed_s=last["elapsed_s"],
    )
    return True


def start_training(args, run, matrix, lock_fd):
    cmd = [
        "uv",
        "run",
        "python",
        "-u",
        "scripts/train_shadow.py",
        "--model",
        run["model"],
        "--task",
        args.task,
        "--reward",
        matrix["protocol"]["reward"],
        "--fixed-budget",
        "--seed",
        str(run["seed"]),
        "--steps",
        str(matrix["steps_per_run"]),
        "--obs-regime",
        run["obs_regime"],
        "--run-name",
        run["run_name"],
        "--device",
        args.device,
    ]
    if run["mask_touch"]:
        cmd.append("--mask-touch")
    print(" ".join(cmd), flush=True)
    console = LOGS / (run["run_name"] + ".console")
    with console.open("x") as out:
        # Keep the matrix lock held even if the scheduler dies before this worker.
        return subprocess.Popen(
            cmd,
            stdout=out,
            stderr=subprocess.STDOUT,
            pass_fds=(lock_fd,),
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )


def attempt_exists(run):
    files = [Path(run[k]) for k in ("log", "checkpoint", "trajectories")]
    files.append(LOGS / (run["run_name"] + ".console"))
    return any(p.exists() for p in files)


def prepare_attempt(run, retry_incomplete):
    if not attempt_exists(run):
        return
    if not retry_incomplete:
        raise RuntimeError(
            f"Partial run {run['run_name']}. Use --retry-incomplete to retain the old "
            "evidence and rerun the cell once the trainer has exited."
        )
    # A console alone is evidence of a launch interrupted before the first JSONL record.
    attempts = run.setdefault("previous_attempts", [])
    while attempt_exists(run):
        attempts.append(run_paths(run["run_name"]))
        run.update(run_paths(f"{run['cell']}_retry{len(attempts)}"))


def schedule(args, path, matrix, lock_fd):
    pending = iter(run for run in matrix["runs"] if run["status"] != "complete")
    active = {}
    errors = []
    exhausted = False
    while active or not (exhausted or errors):
        for process, run in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[process]
            try:
                if code or not reconcile(run, matrix):
                    raise RuntimeError(
                        f"{run['run_name']} did not finish. Read {LOGS / run['run_name']}.console."
                    )
                print(
                    f"{run['cell']} finished: {run['success_rate']:.1%}, {run['elapsed_s']:.1f}s",
                    flush=True,
                )
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                run["status"] = "failed"
                errors.append(exc)
            write_json(path, matrix)
        while len(active) < args.jobs and not (exhausted or errors):
            run = next(pending, None)
            if run is None:
                exhausted = True
                break
            try:
                prepare_attempt(run, args.retry_incomplete)
                run["status"] = "training"
                write_json(path, matrix)
                process = start_training(args, run, matrix, lock_fd)
                active[process] = run
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                if run["status"] == "training":
                    run["status"] = "failed"
                errors.append(exc)
                write_json(path, matrix)
        if active:
            time.sleep(0.5)
    if errors:
        raise RuntimeError("; ".join(str(e) for e in errors)) from errors[0]


def drive(args, path, lock_fd):
    matrix = protocol(args.task)
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[k] != matrix[k] for k in ("task", "steps_per_run", "seeds", "protocol")):
            raise ValueError(f"Existing {path} was created with a different protocol")
        if [r["cell"] for r in saved["runs"]] != [r["cell"] for r in matrix["runs"]]:
            raise ValueError("Existing matrix contains different cells")
        matrix = saved
    for run in matrix["runs"]:
        if reconcile(run, matrix):
            continue
        if attempt_exists(run):
            run["status"] = "incomplete"
        elif run["status"] == "complete":
            raise FileNotFoundError(run["log"])
    write_json(path, matrix)
    print(dict(Counter(r["status"] for r in matrix["runs"])), flush=True)
    if args.manifest_only:
        return
    schedule(args, path, matrix, lock_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_PREFIX, default="BlockRotateZ")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--manifest-only", action="store_true", help="index the protocol and existing logs"
    )
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument(
        "--jobs", type=int, default=1, help="maximum simultaneous independent trainers (default 1)"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    name = "b3_matrix" if args.task == "BlockRotateZ" else "b4_egg_matrix"
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        drive(args, LOGS / f"{name}.json", lock.fileno())


if __name__ == "__main__":
    main()
