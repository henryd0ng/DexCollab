"""Calibrate contact prediction and instantaneous fault sensitivity on B3 replay episodes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.topology import adjacency_matrix
from dexcollab.models.monolithic import goal_features


def angular_increments(orientation):
    """World-frame shortest rotation vector per step in radians from wxyz orientations."""
    q = np.asarray(orientation, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norms < 1e-10):
        raise ValueError("Zero quaternion in replay")
    q = q / norms
    before, after = q[:, :-1], q[:, 1:]
    v0, v1 = before[..., 1:], after[..., 1:]
    scalar = np.sum(before * after, axis=-1, keepdims=True)
    vector = before[..., :1] * v1 - after[..., :1] * v0 - np.cross(v1, v0)
    vector *= np.where(scalar < 0, -1, 1)
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2 * np.arctan2(length, np.abs(scalar))
    return vector * np.divide(angle, length, out=np.full_like(angle, 2.0), where=length > 0)


def _fit_predict(features, target, test, ridge):
    # Fit every statistic, including intercept and scaling, on complete training episodes.
    x = features[~test].reshape(-1, features.shape[-1])
    y = target[~test].reshape(-1, target.shape[-1])
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - mu) / scale
    intercept = y.mean(axis=0)
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += ridge * len(x)
    weights = np.linalg.solve(gram, z.T @ (y - intercept))
    holdout_z = (features[test] - mu) / scale
    return intercept + holdout_z @ weights, np.abs(holdout_z).max(axis=(0, 1))


def contact_probe(spec, obs, achieved, desired, regime, folds=4, ridge=0.01):
    """Cross-fitted incremental multivariate R² for the next angular increment."""
    raw = obs[:, :-1].astype(np.float64)
    target = angular_increments(achieved[..., 3:])
    sst = np.square(target - target.mean(axis=(0, 1))).sum()
    if sst <= 0 or len(raw) % folds or folds < 2 or ridge <= 0:
        raise ValueError(
            "Probe requires rotation variation, equal episode folds and positive ridge"
        )
    fold_id = np.arange(len(raw)) % folds
    nodes = {}
    for name in AGENTS:
        node = spec.nodes[name]
        base = raw[..., list(node.qpos_indices + node.qvel_indices)]
        if regime == "shared" or name == "palm_wrist":
            base = np.concatenate((base, achieved[:, :-1], desired), axis=-1)
        touch = raw[..., list(node.touch_indices)]
        r2 = {}
        max_touch_z = 0.0
        for key, features in (
            ("base_r2", base),
            ("with_touch_r2", np.concatenate((base, touch), -1)),
        ):
            sse = 0.0
            for fold in range(folds):
                test = fold_id == fold
                pred, max_abs_z = _fit_predict(features, target, test, ridge)
                if key == "with_touch_r2":
                    max_touch_z = max(max_touch_z, float(max_abs_z[-touch.shape[-1] :].max()))
                sse += np.square(pred - target[test]).sum()
            r2[key] = float(1 - sse / sst)
        nodes[name] = dict(
            **r2, delta_r2=r2["with_touch_r2"] - r2["base_r2"], max_abs_heldout_touch_z=max_touch_z
        )
    return {"nodes": nodes, "episodes": len(raw), "transitions": raw.shape[0] * raw.shape[1]}


def jacobian_blocks(policy, spec, obs, achieved, desired, topology, times):
    """Mean direct Jacobian block norms on the final actor's rollout states.

    Standard deviations are frozen. Differentiating before clipping retains saturation
    effects. One reverse pass per actuator suffices because hands in the batch are independent.
    """

    def frames(x):
        return torch.from_numpy(x[:, times].reshape(-1, x.shape[-1])).float()

    x = goal_features(frames(obs), frames(achieved), frames(desired))
    norm = policy.normalizer
    u = ((x - norm.offset) * norm.inv_std).detach().requires_grad_(True)
    actions = policy.actor(policy.actor_state(u.clamp(-norm.clip, norm.clip)))
    summed = actions.sum(dim=0)
    jac = (
        torch.stack(
            [
                torch.autograd.grad(summed[i], u, retain_graph=i + 1 < len(summed))[0]
                for i in range(len(summed))
            ],
            dim=1,
        )
        .detach()
        .numpy()
    )
    if not np.isfinite(jac).all():
        raise ValueError("Nonfinite actor Jacobian")
    n = len(AGENTS)
    reach = np.ones((n, n), bool)
    if topology != "monolithic_mlp":
        adj = np.eye(n, dtype=int) + adjacency_matrix(topology)
        reach = np.linalg.matrix_power(adj, policy.actor.message_rounds) > 0
    matrices = {}
    for kind in ("private", "touch"):
        norms = np.empty((len(x), n, n), dtype=np.float64)
        for i, name in enumerate(AGENTS):
            rows = jac[:, list(spec.nodes[name].action_indices)]
            for j, source in enumerate(AGENTS):
                node = spec.nodes[source]
                cols = node.touch_indices
                if kind == "private":
                    cols = node.qpos_indices + node.qvel_indices + cols
                block = rows[..., list(cols)]
                if not reach[i, j] and np.count_nonzero(block):
                    raise RuntimeError(f"Forbidden gradient from {source} to {name}")
                norms[:, i, j] = np.linalg.norm(block, axis=(1, 2))
        matrices[kind + "_mean_frobenius"] = norms.mean(axis=0).tolist()
        if kind == "private":
            offdiag = np.where(np.eye(n, dtype=bool), 0.0, norms)
            matrices["other_nodes_mean_frobenius"] = (
                np.linalg.norm(offdiag, axis=1).mean(0).tolist()
            )
    return dict(**matrices, frames=len(x))


def _verify(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Content hash mismatch for {path}")


def calibrate(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    if manifest["task"] != "BlockRotateZ" or any(
        r["status"] != "complete" for r in manifest["runs"]
    ):
        raise ValueError("Expected a complete BlockRotateZ training manifest")
    spec = ShadowHandSpec.load()
    times = [0, 25, 50, 75, 99]
    runs = []
    for r in manifest["runs"]:
        for key in ("trajectories", "checkpoint"):
            _verify(r[key], r[key + "_sha256"])
        with np.load(r["trajectories"]) as data:
            obs, achieved, desired = (data[k] for k in ("observations", "achieved", "desired"))
        if obs.shape != (16, 101, spec.observation_dim) or not np.isfinite(obs).all():
            raise ValueError(f"Unexpected replay shape or values for {r['run_name']}")
        policy, _ = load_actor_checkpoint(r["checkpoint"], device="cpu")
        probe = contact_probe(spec, obs, achieved, desired, r["obs_regime"])
        jac = jacobian_blocks(policy, spec, obs, achieved, desired, r["model"], times)
        if r["mask_touch"] and np.count_nonzero(jac["touch_mean_frobenius"]):
            raise RuntimeError("Masked policy responds to tactile inputs")
        keys = (
            "run_name",
            "model",
            "obs_regime",
            "mask_touch",
            "seed",
            "trajectories",
            "trajectories_sha256",
            "checkpoint",
            "checkpoint_sha256",
        )
        runs.append({**{k: r[k] for k in keys}, "contact_probe": probe, "jacobian": jac})
    return {
        "task": manifest["task"],
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "node_order": AGENTS,
        "trajectory_set": "final batch of 16 complete B3 training episodes",
        "probe_target": "shortest world-frame rotation vector over the next 40 ms (radians)",
        "probe_ridge_per_training_row": 0.01,
        "probe_fold": "episode index modulo 4",
        "probe_base": "own joints and velocities, plus allowed object pose and goal",
        "probe_extra": "current native local touch in replay, including post-hoc masked cells",
        "jacobian_times": times,
        "jacobian_axes": ["action recipient", "observation source"],
        "jacobian_units": "unitless action per frozen training SD, differentiating before clipping",
        "device": "cpu",
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/logs/b3_matrix.json"))
    parser.add_argument("--output", type=Path, default=Path("results/logs/b4_theory.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = calibrate(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(f"Calibrated {len(report['runs'])} frozen actors on recorded B3 episodes.")


if __name__ == "__main__":
    main()
