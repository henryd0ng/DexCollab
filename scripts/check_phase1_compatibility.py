"""Record or verify exact deterministic action fingerprints for all 72 Phase 1 actors."""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec

BASELINE_COMMIT = "28b15f5"
DEFAULT_OUTPUT = Path("results/logs/t1_phase1_fingerprints.json")
MANIFEST = Path("results/logs/b5_reevaluation.json")
TIMES = [0, 25, 50, 75, 99]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(value):
    value = np.ascontiguousarray(value, dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite deterministic action in compatibility check")
    return hashlib.sha256(value.tobytes()).hexdigest()


def trajectory_banks():
    """Use the same archived healthy training states for every actor on each task."""
    banks, sources = {}, {}
    for manifest in ("b3_matrix", "b4_egg_matrix"):
        document = json.loads(Path(f"results/logs/{manifest}.json").read_text())
        candidates = [
            row
            for row in document["runs"]
            if row["model"] == "monolithic_mlp"
            and row["obs_regime"] == "shared"
            and not row["mask_touch"]
            and row["seed"] == 42
            and row["status"] == "complete"
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one completed seed-42 state bank in {manifest}")
        source = candidates[0]
        if digest(source["trajectories"]) != source["trajectories_sha256"]:
            raise ValueError("Archived trajectory bank changed")
        with np.load(source["trajectories"]) as archive:
            bank = tuple(
                archive[key][:, TIMES].reshape(-1, archive[key].shape[-1]).copy()
                for key in ("observations", "achieved", "desired")
            )
        banks[document["task"]] = bank
        sources[document["task"]] = {
            "path": source["trajectories"],
            "sha256": source["trajectories_sha256"],
            "episodes": 16,
            "times": TIMES,
            "states": len(bank[0]),
            "origin": "Archived healthy stochastic training episodes; no evaluation labels",
        }
    return banks, sources


def compute_fingerprints():
    """Load all archived weights strictly and hash actions on physical and numerical probes."""
    torch.set_num_threads(1)
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest["runs"]
    if not manifest["complete"] or len(rows) != 72 or len({r["run_name"] for r in rows}) != 72:
        raise ValueError("Expected exactly the 72 completed B5 checkpoint records")
    banks, sources = trajectory_banks()
    spec = ShadowHandSpec.load()
    feature_dim = spec.observation_dim + spec.goal_dim + 4
    rng = np.random.default_rng(20261207)
    probes = np.concatenate(
        (np.zeros((1, feature_dim)), rng.normal(0, 3, (31, feature_dim)))
    ).clip(-5, 5).astype(np.float32)
    normalized = torch.from_numpy(probes)
    fingerprints = []
    with torch.inference_mode():
        for row in rows:
            checkpoint_sha = digest(row["checkpoint"])
            if checkpoint_sha != row["checkpoint_sha256"]:
                raise ValueError(f"Archived checkpoint changed: {row['checkpoint']}")
            policy, meta = load_actor_checkpoint(
                row["checkpoint"], expected_progress=(row["steps"], row["updates"])
            )
            if meta["args"]["seed"] != row["seed"] or meta["args"]["task"] != row["task"]:
                raise ValueError(f"Checkpoint metadata mismatch: {row['run_name']}")
            physical_actions = policy.act(*banks[row["task"]], deterministic=True)
            numerical_actions = policy.actor(policy.actor_state(normalized)).cpu().numpy()
            fingerprints.append(
                {
                    "run_name": row["run_name"],
                    "checkpoint": row["checkpoint"],
                    "checkpoint_sha256": checkpoint_sha,
                    "task": row["task"],
                    "seed": row["seed"],
                    "steps": row["steps"],
                    "updates": row["updates"],
                    "healthy_action_sha256": array_digest(physical_actions),
                    "normalized_probe_action_sha256": array_digest(numerical_actions),
                    "healthy_action_shape": list(physical_actions.shape),
                    "normalized_probe_action_shape": list(numerical_actions.shape),
                }
            )
    return {
        "manifest": str(MANIFEST),
        "manifest_sha256": digest(MANIFEST),
        "device": "cpu",
        "torch_threads": 1,
        "torch_version": version("torch"),
        "numpy_version": version("numpy"),
        "action_encoding": "C-order float32 raw bytes; deterministic tanh(mean), no sampling",
        "trajectory_banks": sources,
        "normalized_probe": {
            "seed": 20261207,
            "shape": list(probes.shape),
            "sha256": array_digest(probes),
            "description": "Zero row then N(0,3^2) clipped to +/-5; numerical regression only",
        },
        "runs": fingerprints,
    }


def verify_fingerprints(path=DEFAULT_OUTPUT):
    baseline = json.loads(Path(path).read_text())
    current = compute_fingerprints()
    if not baseline.get("baseline_commit", "").startswith(BASELINE_COMMIT):
        raise ValueError("Fingerprint baseline does not identify clean Phase 1 commit")
    changed = [key for key, value in current.items() if baseline.get(key) != value]
    if changed:
        old = {row["run_name"]: row for row in baseline["runs"]}
        names = [r["run_name"] for r in current["runs"] if old.get(r["run_name"]) != r]
        raise AssertionError(f"Phase 1 fingerprint regression: fields={changed}, runs={names}")
    return len(current["runs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Create the pre-change baseline")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.record:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if not commit.startswith(BASELINE_COMMIT):
            parser.error("Record only against the clean Phase 1 HEAD 28b15f5")
        source_files = (
            "src/dexcollab/algos/sac_her.py",
            "src/dexcollab/models/graph_policy.py",
            "src/dexcollab/models/monolithic.py",
            "src/dexcollab/envs/topology.py",
        )
        for path in source_files:
            original = subprocess.check_output(["git", "show", f"{commit}:{path}"])
            if original != Path(path).read_bytes():
                parser.error(f"Cannot record altered Phase 1 inference code: {path}")
        report = {
            "baseline_commit": commit,
            "baseline_source_sha256": {path: digest(path) for path in source_files},
            **compute_fingerprints(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Recorded {len(report['runs'])}/72 Phase 1 action fingerprints at {args.output}")
    else:
        count = verify_fingerprints(args.output)
        print(f"Verified {count}/72 unchanged checkpoint hashes and exact action fingerprints")


if __name__ == "__main__":
    main()
