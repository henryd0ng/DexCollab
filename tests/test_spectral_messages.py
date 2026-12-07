"""Exact nodewise message constraints, checkpoint persistence and captured inference."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch

from dexcollab.algos.sac_her import ActorPolicy
from dexcollab.envs import topology as graphs
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.graph_policy import GraphActor
from dexcollab.utils.theory import compute_jacobian_coupling


@pytest.mark.parametrize("name", ("jacobian_mst_block", "jacobian_mst_egg"))
def test_named_mst_and_persisted_custom_edges_have_same_budget(name, monkeypatch):
    actor = GraphActor(ShadowHandSpec.load(), name)
    expected = graphs.adjacency_matrix(name)
    assert len(actor.topology_edges) == 5
    assert actor.compute_counts()["communication_scalars"] == 160
    assert graphs.communication_scalars(name, 16, edges=actor.topology_edges) == 160
    monkeypatch.setattr(graphs, "_THEORY", Path("/nonexistent/calibration.json"))
    replica = GraphActor(ShadowHandSpec.load(), name, topology_edges=actor.topology_edges)
    np.testing.assert_array_equal(
        graphs.adjacency_matrix(name, edges=replica.topology_edges), expected
    )
    assert replica.compute_counts()["communication_scalars"] == 160


def test_persisted_custom_coupling_does_not_reopen_calibration(monkeypatch):
    spec = ShadowHandSpec.load()
    actor = GraphActor(spec, "jacobian_mst_block", msg_spectral_norm=True)
    links = graphs.adjacency_matrix(actor.topology, edges=actor.topology_edges)
    monkeypatch.setattr(graphs, "_THEORY", Path("/nonexistent/calibration.json"))
    policy = ActorPolicy(actor, actor.feature_dim, "cpu")
    obs = np.zeros((1, spec.observation_dim), dtype=np.float32)
    pose = np.zeros((1, spec.goal_dim), dtype=np.float32)
    pose[..., 3] = 1
    measured = compute_jacobian_coupling(policy, spec, obs, pose, pose)
    private = np.asarray(measured["private_rms_frobenius"])
    assert measured["frames"] == 1
    assert np.count_nonzero(private[~(links | np.eye(6, dtype=bool))]) == 0


@pytest.mark.parametrize("edges", (
    [(0, 1)] * 5,
    [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
    [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)],
    [(0, 1), (0, 2), (0, 3), (0, 4)],
    [(0, 1), (0, 2), (0, 3), (0, 4), (0, 6)],
))
def test_custom_topologies_reject_invalid_five_edge_trees(edges):
    with pytest.raises(ValueError):
        graphs.adjacency_matrix("custom", edges=edges)


def test_exact_svd_projection_is_nodewise_and_default_is_noop():
    spec = ShadowHandSpec.load()
    actor = GraphActor(spec, "thumb_star", msg_spectral_norm=True)
    assert actor.messages.weight.shape == (6, 64, 16)
    with torch.no_grad():
        actor.messages.weight.mul_(0.1)
        actor.messages.weight[2].mul_(100)
    before = actor.messages.weight.detach().clone()
    assert torch.linalg.svdvals(before[2])[0] > 1
    actor.project_messages_()
    norms = torch.linalg.svdvals(actor.messages.weight)[..., 0]
    assert (norms <= 1.001).all()
    for node in (0, 1, 3, 4, 5):
        torch.testing.assert_close(actor.messages.weight[node], before[node], atol=0, rtol=0)
    assert actor.messages.weight[2].norm() < before[2].norm()

    legacy = GraphActor(spec, "thumb_star")
    legacy.load_state_dict(actor.state_dict())
    with torch.no_grad():
        legacy.messages.weight.mul_(10)
    before = legacy.messages.weight.detach().clone()
    legacy.project_messages_()
    torch.testing.assert_close(legacy.messages.weight, before, atol=0, rtol=0)
    assert set(legacy.state_dict()) == set(actor.state_dict())


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_spectral_weights_reload_and_distribution_match_forward(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    spec = ShadowHandSpec.load()
    actor = GraphActor(spec, "jacobian_mst_block", msg_spectral_norm=True).to(device)
    with torch.no_grad():
        actor.messages.weight.mul_(10)
    actor.project_messages_()
    states = torch.randn(5, actor.feature_dim, device=device)
    expected = actor(states)
    mean, log_std = actor.distribution(states)
    # CUDA index_add retains Phase 1's atomic aggregation and can differ by roundoff.
    torch.testing.assert_close(mean.tanh(), expected, atol=1e-8, rtol=1e-6)
    assert (log_std >= -5).all() and (log_std <= 2).all()
    buffer = io.BytesIO()
    torch.save(actor.state_dict(), buffer)
    buffer.seek(0)
    replica = GraphActor(
        spec, "jacobian_mst_block", topology_edges=actor.topology_edges, msg_spectral_norm=True
    ).to(device)
    replica.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
    assert (torch.linalg.svdvals(replica.messages.weight)[..., 0] <= 1.001).all()
    assert (replica(states) - expected).abs().max() < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_projected_messages_support_cuda_graph_replay_after_parameter_update():
    actor = GraphActor(
        ShadowHandSpec.load(), "jacobian_mst_block", msg_spectral_norm=True
    ).cuda()
    state = torch.randn(3, actor.feature_dim, device="cuda")
    with torch.no_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                actor(state)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = actor(state)
        # An optimizer-like change is followed by exact projection outside capture.
        actor.messages.weight.mul_(10)
        actor.project_messages_()
        expected = actor(state)
        graph.replay()
        torch.cuda.synchronize()
    assert (torch.linalg.svdvals(actor.messages.weight)[..., 0] <= 1.001).all()
    torch.testing.assert_close(captured, expected, atol=1e-7, rtol=1e-6)
