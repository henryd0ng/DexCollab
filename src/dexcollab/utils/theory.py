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
    """Fit ridge on training-fold standardized, clipped and re-centered features.

    The held-out maximum is measured *before* clipping. Clipping is a fixed
    preprocessing rule, not a fitted hyperparameter or a cap on reported R².
    """
    features, target = np.asarray(features, dtype=np.float64), np.asarray(target, dtype=np.float64)
    test = np.asarray(test, dtype=bool)
    if (
        features.ndim != 3
        or target.ndim != 3
        or features.shape[:2] != target.shape[:2]
        or test.shape != (len(features),)
        or not test.any()
        or test.all()
        or not np.isfinite(features).all()
        or not np.isfinite(target).all()
        or not np.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Expected finite episode features and targets, two folds and positive ridge")
    # Fit every statistic, including intercept and scaling, on complete training episodes.
    x = features[~test].reshape(-1, features.shape[-1])
    y = target[~test].reshape(-1, target.shape[-1])
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = np.clip((x - mu) / scale, -5.0, 5.0)
    # Clipping changes the training mean: re-center to keep the intercept unpenalized.
    clipped_mean = z.mean(axis=0)
    z = z - clipped_mean
    intercept = y.mean(axis=0)
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += ridge * len(x)
    weights = np.linalg.solve(gram, z.T @ (y - intercept))
    holdout_z = (features[test] - mu) / scale
    max_abs_z = np.abs(holdout_z).max(axis=(0, 1))
    prediction = intercept + (np.clip(holdout_z, -5.0, 5.0) - clipped_mean) @ weights
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite clipped ridge prediction")
    return prediction, max_abs_z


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
    return {
        "nodes": nodes,
        "episodes": len(raw),
        "transitions": raw.shape[0] * raw.shape[1],
        "feature_clip_training_sd": 5.0,
        "feature_center_after_clipping": "training fold only",
    }


def _theory_adjacency(topology):
    """Accept a named graph, boolean adjacency, or anatomical index/name edge pairs."""
    if isinstance(topology, str):
        return adjacency_matrix(topology)
    n = len(AGENTS)
    raw = np.asarray(topology)
    if raw.shape == (n, n):
        if not np.isin(raw, [False, True]).all():
            raise ValueError("Adjacency entries must be boolean")
        links = raw.astype(bool)
        if np.diag(links).any() or not np.array_equal(links, links.T):
            raise ValueError("Expected an undirected graph without self-loops")
        return links
    links = np.zeros((n, n), dtype=bool)
    for edge in topology:
        if len(edge) != 2:
            raise ValueError("Each undirected edge needs two endpoints")
        endpoints = []
        for value in edge:
            if isinstance(value, str):
                value = AGENTS.index(value)
            if not isinstance(value, (int, np.integer)) or not 0 <= value < n:
                raise ValueError("Edge endpoint is not an anatomical node index")
            endpoints.append(value)
        i, j = endpoints
        if i == j or links[i, j]:
            raise ValueError("Self-loops and duplicate undirected edges are not allowed")
        links[i, j] = links[j, i] = True
    return links


def _coupling_matrix(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (len(AGENTS), len(AGENTS)) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 6 × 6 coupling matrix")
    if (matrix < 0).any():
        raise ValueError("Coupling norms must be nonnegative")
    return matrix


def missing_edge_cut_energy(matrix, topology):
    """Return directed missing-block squared energy and L1, excluding the diagonal.

    Rows are action recipients, columns private observation sources. For RMS
    Frobenius coupling, L2 equals the empirical mean of missing Jacobian energies;
    squaring a *mean* Frobenius coupling is a different statistic.
    """
    matrix = _coupling_matrix(matrix)
    missing = ~(_theory_adjacency(topology) | np.eye(len(AGENTS), dtype=bool))
    return {"l2": float(np.square(matrix[missing]).sum()), "l1": float(matrix[missing].sum())}


def select_jacobian_mst(matrix, num_edges=5):
    """Deterministic maximum spanning tree for W_ij = M_ij² + M_ji².

    Exactly five undirected edges connect the six anatomical nodes. Ties are
    resolved lexicographically by endpoint indices; returned edges are sorted.
    This minimizes squared missing-edge energy over spanning trees, not L1.
    """
    matrix = _coupling_matrix(matrix)
    n = len(AGENTS)
    if num_edges != n - 1:
        raise ValueError("A six-node spanning tree requires exactly five edges")
    energy = np.square(matrix) + np.square(matrix.T)
    candidates = sorted((-energy[i, j], i, j) for i in range(n) for j in range(i + 1, n))
    parents = list(range(n))

    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    edges = []
    for _, i, j in candidates:
        first, second = root(i), root(j)
        if first != second:
            parents[first] = second
            edges.append((i, j))
            if len(edges) == num_edges:
                break
    return sorted(edges)


def compute_jacobian_coupling(
    policy, spec, obs, achieved, desired, *, times=None, batch_size=256, topology=None
):
    """Differentiate frozen deterministic actions at fixed healthy observations.

    Inputs are aligned frames (..., feature_dim), or episode arrays with explicit
    ``times``. Derivatives are with respect to normalized private inputs *before*
    clipping, in frozen training-SD units. Shared pose/goal remain fixed. Returns
    both E||J_ij||F (Phase 1 convention) and sqrt(E||J_ij||F²) (energy coupling).
    Each actuator is differentiated independently, avoiding cancellation in block
    gradients. Exact zeros are checked for every graph-unreachable private block.
    No rollout, fit, or parameter update is performed.
    """
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Jacobian batch_size must be a positive integer")

    def frames(values, width):
        values = np.asarray(values)
        if times is not None:
            if values.ndim != 3:
                raise ValueError("Selected times require episode arrays")
            values = values[:, times]
        if values.ndim < 2 or values.shape[-1] != width or not np.isfinite(values).all():
            raise ValueError("Unexpected observation/goal shape or nonfinite values")
        return values.reshape(-1, width)

    observations = frames(obs, spec.observation_dim)
    goals = [frames(values, spec.goal_dim) for values in (achieved, desired)]
    total = len(observations)
    if total == 0 or any(len(values) != total for values in goals):
        raise ValueError("Jacobian observations and goals must contain aligned nonempty frames")
    n = len(AGENTS)
    topology = getattr(policy.actor, "topology", "monolithic_mlp") if topology is None else topology
    reach = np.ones((n, n), dtype=bool)
    if not isinstance(topology, str) or topology not in ("monolithic", "monolithic_mlp"):
        persisted_edges = getattr(policy.actor, "topology_edges", None)
        effective_topology = (
            persisted_edges
            if persisted_edges is not None
            and isinstance(topology, str)
            and topology == getattr(policy.actor, "topology", None)
            else topology
        )
        adjacency = np.eye(n, dtype=int) + _theory_adjacency(effective_topology)
        reach = np.linalg.matrix_power(adjacency, policy.actor.message_rounds) > 0
    samples = {kind: [] for kind in ("private", "touch")}
    norm = policy.normalizer
    for start in range(0, total, batch_size):
        inputs = [
            torch.as_tensor(values[start : start + batch_size], device=policy.device).float()
            for values in (observations, *goals)
        ]
        with torch.enable_grad():
            x = goal_features(*inputs)
            u = ((x - norm.offset) * norm.inv_std).detach().requires_grad_(True)
            actions = policy.actor(policy.actor_state(u.clamp(-norm.clip, norm.clip)))
            summed = actions.sum(dim=0)
            jac = torch.stack(
                [
                    torch.autograd.grad(summed[i], u, retain_graph=i + 1 < len(summed))[0]
                    for i in range(len(summed))
                ],
                dim=1,
            ).detach().cpu().numpy()
        if not np.isfinite(jac).all():
            raise ValueError("Nonfinite actor Jacobian")
        for kind, chunks in samples.items():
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
                    norms[:, i, j] = np.linalg.norm(block.astype(np.float64), axis=(1, 2))
            chunks.append(norms)
    matrices = {}
    for kind, chunks in samples.items():
        norms = np.concatenate(chunks)
        matrices[kind + "_mean_frobenius"] = norms.mean(axis=0).tolist()
        matrices[kind + "_rms_frobenius"] = np.sqrt(np.square(norms).mean(axis=0)).tolist()
        if kind == "private":
            offdiag = np.where(np.eye(n, dtype=bool), 0.0, norms)
            others = np.linalg.norm(offdiag, axis=1)
            matrices["other_nodes_mean_frobenius"] = others.mean(axis=0).tolist()
            matrices["other_nodes_rms_frobenius"] = np.sqrt(np.square(others).mean(axis=0)).tolist()
    return dict(**matrices, frames=total)


def jacobian_blocks(policy, spec, obs, achieved, desired, topology, times):
    """Phase 1-compatible entry point; mean norms retain their original interpretation."""
    return compute_jacobian_coupling(
        policy, spec, obs, achieved, desired, topology=topology, times=times
    )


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
        "probe_clip_training_sd": 5.0,
        "probe_center_after_clipping": "training fold only",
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
    parser.add_argument("--output", type=Path, default=Path("results/logs/t1_contact_probe.json"))
    args = parser.parse_args()
    if args.output.name.startswith(tuple(f"b{i}_" for i in range(6))):
        parser.error("Phase 1 b0_–b5_ logs are immutable; use a t1_ output path")
    torch.set_num_threads(1)
    report = calibrate(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(f"Calibrated {len(report['runs'])} frozen actors on recorded B3 episodes.")


if __name__ == "__main__":
    main()
