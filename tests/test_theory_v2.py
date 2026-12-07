"""Energy accounting, deterministic tree selection and stable held-out diagnostics."""

import numpy as np
import pytest
import torch

from dexcollab.algos.sac_her import ActorPolicy
from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.graph_policy import GraphActor
from dexcollab.utils.theory import (
    _fit_predict,
    compute_jacobian_coupling,
    missing_edge_cut_energy,
    select_jacobian_mst,
)


@pytest.mark.parametrize("seed", range(8))
def test_mst_has_five_connected_edges_and_no_more_energy_than_any_star(seed):
    matrix = np.random.default_rng(seed).uniform(0, 3, size=(6, 6))
    edges = select_jacobian_mst(matrix)
    assert len(edges) == len(set(edges)) == 5
    assert all(0 <= i < j < 6 for i, j in edges)
    reached = {0}
    for _ in range(5):
        for i, j in edges:
            if i in reached or j in reached:
                reached.update((i, j))
    assert reached == set(range(6))
    cut = missing_edge_cut_energy(matrix, edges)["l2"]
    for center in range(6):
        star = [(center, other) for other in range(6) if other != center]
        assert cut <= missing_edge_cut_energy(matrix, star)["l2"] + 1e-12
    assert edges == select_jacobian_mst(matrix.copy())


def test_mst_uses_both_directions_and_resolves_ties_by_endpoint():
    matrix = np.ones((6, 6))
    assert select_jacobian_mst(matrix) == [(0, i) for i in range(1, 6)]
    # The largest three edges form a cycle: only two can be retained.
    matrix[1, 0], matrix[2, 1], matrix[0, 2] = 10, 9, 8
    assert select_jacobian_mst(matrix) == [(0, 1), (0, 3), (0, 4), (0, 5), (1, 2)]
    assert select_jacobian_mst(matrix) == select_jacobian_mst(matrix.T)


def test_cut_counts_directed_missing_blocks_but_never_self_blocks():
    matrix = np.arange(36, dtype=float).reshape(6, 6)
    np.fill_diagonal(matrix, 1e6)
    no_comm = missing_edge_cut_energy(matrix, "no_comm")
    full = missing_edge_cut_energy(matrix, "full_graph")
    assert full == {"l2": 0.0, "l1": 0.0}
    pair = missing_edge_cut_energy(matrix, [(0, 1)])
    assert no_comm["l2"] - pair["l2"] == matrix[0, 1] ** 2 + matrix[1, 0] ** 2
    assert no_comm["l1"] - pair["l1"] == matrix[0, 1] + matrix[1, 0]
    assert missing_edge_cut_energy(matrix, [(AGENTS[0], AGENTS[1])]) == pair


@pytest.mark.parametrize("matrix", [np.zeros((5, 5)), np.full((6, 6), np.nan), -np.ones((6, 6))])
def test_invalid_coupling_is_rejected(matrix):
    with pytest.raises(ValueError):
        select_jacobian_mst(matrix)
    with pytest.raises(ValueError):
        missing_edge_cut_energy(matrix, "no_comm")


def test_invalid_edges_and_non_tree_budget_are_rejected():
    matrix = np.ones((6, 6))
    for edges in ([(0, 0)], [(0, 1), (1, 0)], [(0, 6)], [(0.5, 1)], np.ones((6, 6))):
        with pytest.raises(ValueError):
            missing_edge_cut_energy(matrix, edges)
    with pytest.raises(ValueError):
        select_jacobian_mst(matrix, num_edges=4)


def test_probe_extreme_holdout_values_saturate_without_hiding_raw_zscore():
    features = np.linspace(-1, 1, 40).reshape(4, 10, 1)
    target = 0.25 + features * 0.3
    test = np.array([False, False, False, True])
    features[test] = 1e3
    moderate, moderate_z = _fit_predict(features, target, test, 0.01)
    features[test] = 1e12
    extreme, extreme_z = _fit_predict(features, target, test, 0.01)
    np.testing.assert_array_equal(moderate, extreme)
    assert extreme_z[0] > moderate_z[0] * 1e8
    assert np.isfinite(extreme).all()
    assert np.abs(extreme).max() < 2
    # The held-out labels are never used to learn the intercept or weights.
    target[test] = 1e20
    np.testing.assert_array_equal(_fit_predict(features, target, test, 0.01)[0], extreme)


def test_probe_recenter_matches_unpenalized_intercept_ridge_solution():
    # An infrequent training outlier makes clipping change the training feature mean.
    features = np.zeros((2, 100, 1))
    features[0, -1] = 100
    features[1, :, 0] = np.linspace(-20, 120, 100)
    targets = 2 + 0.2 * features
    ridge = 0.01
    predicted, _ = _fit_predict(features, targets, [False, True], ridge)
    training = features[0]
    mean, std = training.mean(0), training.std(0)
    standardized = np.clip((training - mean) / std, -5, 5)
    design = np.column_stack((np.ones(100), standardized))
    penalty = np.diag([0, ridge * 100])
    solution = np.linalg.solve(design.T @ design + penalty, design.T @ targets[0])
    heldout = np.column_stack((np.ones(100), np.clip((features[1] - mean) / std, -5, 5)))
    np.testing.assert_allclose(predicted[0], heldout @ solution, rtol=1e-12, atol=1e-12)


def test_jacobian_rms_energy_and_means_preserve_phase1_isolation():
    torch.manual_seed(19)
    spec = ShadowHandSpec.load()
    actor = GraphActor(spec, "no_comm", local_enc_dims=(4,), head_hidden_dims=(4,))
    policy = ActorPolicy(actor, actor.feature_dim, "cpu")
    rng = np.random.default_rng(19)
    obs = rng.normal(size=(3, 4, spec.observation_dim)).astype(np.float32)
    pose = np.zeros((3, 4, spec.goal_dim), dtype=np.float32)
    pose[..., 3] = 1.0
    result = compute_jacobian_coupling(policy, spec, obs, pose, pose, times=[0, 2], batch_size=2)
    flattened = compute_jacobian_coupling(
        policy, spec, obs[:, [0, 2]], pose[:, [0, 2]], pose[:, [0, 2]], batch_size=6
    )
    assert result["frames"] == 6
    np.testing.assert_array_equal(result["other_nodes_mean_frobenius"], np.zeros(6))
    np.testing.assert_array_equal(result["other_nodes_rms_frobenius"], np.zeros(6))
    for kind in ("private", "touch"):
        mean = np.asarray(result[kind + "_mean_frobenius"])
        rms = np.asarray(result[kind + "_rms_frobenius"])
        assert (rms >= mean - 1e-15).all()
        assert (np.diag(rms) > 0).all()
        assert missing_edge_cut_energy(rms, "no_comm")["l2"] == 0.0
        np.testing.assert_allclose(mean, flattened[kind + "_mean_frobenius"], rtol=1e-6)

