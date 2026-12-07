"""Differentiate every probe action through the deployment observation and graph paths."""

from itertools import combinations

import numpy as np
import pytest
import torch

from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.topology import (
    adjacency_matrix,
    communication_scalars,
    edge_count,
    neighbor_mean,
)
from dexcollab.models.graph_policy import GraphActor
from dexcollab.models.monolithic import RunningMeanStd, goal_features

# Independent reference graphs in order thumb, FF, MF, RF, LF, palm-wrist.
EDGES = {
    "no_comm": (),
    "adjacent_chain": ((5, 0), (0, 1), (1, 2), (2, 3), (3, 4)),
    "thumb_star": tuple((0, j) for j in range(1, 6)),
    "palm_star": tuple((5, j) for j in range(5)),
    "full_graph": tuple(combinations(range(6), 2)),
}


def expected_adjacency(name):
    expected = np.zeros((6, 6), dtype=bool)
    for i, j in EDGES[name]:
        expected[i, j] = expected[j, i] = True
    return expected


@pytest.mark.parametrize("topology", EDGES)
def test_graph_and_communication_budget(topology):
    links = adjacency_matrix(topology)
    np.testing.assert_array_equal(links, expected_adjacency(topology))
    assert edge_count(topology) == len(EDGES[topology])
    assert communication_scalars(topology, 16) == 2 * len(EDGES[topology]) * 16
    assert communication_scalars(topology, 16, rounds=2) == 4 * len(EDGES[topology]) * 16
    assert communication_scalars(topology, 16, rounds=0) == 0


def test_neighbor_mean_routes_only_active_senders():
    messages = torch.arange(6.0).reshape(1, 6, 1)
    # An anomalous sender must not contaminate an unrelated finger or the sender itself.
    messages[0, 1, 0] = float("nan")
    actual = neighbor_mean(messages, adjacency_matrix("palm_star"))
    torch.testing.assert_close(actual[0, :5, 0], torch.full((5,), 5.0))
    assert actual[0, 5, 0].isnan()
    clean = torch.arange(6.0).reshape(1, 6, 1)
    torch.testing.assert_close(
        neighbor_mean(clean, adjacency_matrix("palm_star"))[0, 5], torch.tensor([2.0])
    )
    torch.testing.assert_close(
        neighbor_mean(messages, adjacency_matrix("no_comm")), torch.zeros_like(messages)
    )


@pytest.fixture(scope="module")
def hand():
    return ShadowHandSpec.load()


@pytest.mark.parametrize("topology", EDGES)
@pytest.mark.parametrize("obs_regime", ("shared", "hub_only"))
@pytest.mark.parametrize("rounds", (0, 1, 2))
def test_per_action_private_and_global_jacobians(hand, topology, obs_regime, rounds):
    # One raw tensor keeps the duplicated achieved pose in the official obs consistent.
    # Positive local probe weights ensure reachable paths cannot disappear by cancellation.
    raw = torch.linspace(0.01, 0.99, 153 + 7, dtype=torch.float64)
    links = adjacency_matrix(topology)

    def actions(x):
        observation = {
            "observation": x[:153],
            "achieved_goal": x[hand.pose_slice],
            "desired_goal": x[153:],
        }
        locals_ = hand.local_observations(observation, obs_regime=obs_regime)
        signals = torch.stack([locals_[name].sum().reshape(1) for name in AGENTS])
        for _ in range(rounds):
            signals = signals + neighbor_mean(signals, links)
        chunks = []
        for i, name in enumerate(AGENTS):
            width = len(hand.nodes[name].action_indices)
            chunks.append(signals[i] * torch.arange(1, width + 1, dtype=x.dtype))
        return torch.cat(chunks)

    jac = torch.autograd.functional.jacobian(actions, raw, vectorize=True)
    # Independent Boolean reachability includes the local encoder/residual on each round.
    stay_or_send = np.eye(6, dtype=int) + expected_adjacency(topology)
    reachable = np.linalg.matrix_power(stay_or_send, rounds) > 0
    start = 0
    for receiver, name in enumerate(AGENTS):
        stop = start + len(hand.nodes[name].action_indices)
        derivatives = jac[start:stop]
        for sender, other in enumerate(AGENTS):
            node = hand.nodes[other]
            columns = node.qpos_indices + node.qvel_indices + node.touch_indices
            block = derivatives[:, list(columns)]
            if reachable[receiver, sender]:
                assert (block > 0).all()
            else:
                assert torch.count_nonzero(block) == 0
        global_grad = torch.cat((derivatives[:, hand.pose_slice], derivatives[:, 153:]), dim=1)
        if obs_regime == "shared" or reachable[receiver, AGENTS.index("palm_wrist")]:
            assert (global_grad > 0).all()
        else:
            assert torch.count_nonzero(global_grad) == 0
        assert torch.count_nonzero(derivatives[:, hand.velocity_slice]) == 0
        start = stop
    assert start == 20


@pytest.fixture(scope="module", autouse=True)
def small_cpu_matmuls():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("topology", EDGES)
@pytest.mark.parametrize("obs_regime", ("shared", "hub_only"))
@pytest.mark.parametrize("rounds", (0, 1, 2))
def test_actual_graph_actor_every_action_jacobian(hand, topology, obs_regime, rounds):
    actor = GraphActor(
        hand,
        topology,
        obs_regime,
        message_rounds=rounds,
        local_enc_dims=(8, 8),
        head_hidden_dims=(8,),
        msg_dim=4,
    ).double()
    # Open every legitimate ReLU path and avoid cancellations when testing reachability.
    with torch.no_grad():
        for weight in actor.parameters():
            weight.fill_(0.05)
    x = torch.full((actor.feature_dim,), 0.1, dtype=torch.double)
    jac = torch.autograd.functional.jacobian(actor, x, vectorize=True)
    reachable = (
        np.linalg.matrix_power(np.eye(6, dtype=int) + expected_adjacency(topology), rounds) > 0
    )
    for i, receiver in enumerate(AGENTS):
        grad = jac[list(hand.nodes[receiver].action_indices)]
        for j, sender in enumerate(AGENTS):
            node = hand.nodes[sender]
            block = grad[:, list(node.qpos_indices + node.qvel_indices + node.touch_indices)]
            if reachable[i, j]:
                assert (block > 0).all()
            else:
                assert torch.count_nonzero(block) == 0
        global_grad = torch.cat((grad[:, hand.pose_slice], grad[:, hand.observation_dim :]), dim=-1)
        if obs_regime == "shared" or reachable[i, AGENTS.index("palm_wrist")]:
            assert (global_grad > 0).all()
        else:
            assert torch.count_nonzero(global_grad) == 0
        assert torch.count_nonzero(grad[:, hand.velocity_slice]) == 0


@pytest.mark.parametrize("regime", ("shared", "hub_only"))
@pytest.mark.parametrize("mask", (False, True))
def test_decentralized_execution_matches_training_adapter(hand, regime, mask):
    actor = GraphActor(hand, "thumb_star", regime, mask)
    raw = torch.randn(2, 3, hand.observation_dim)
    goal = torch.randn(2, 3, hand.goal_dim)
    pose = raw[..., hand.pose_slice]
    norm = RunningMeanStd(actor.feature_dim)
    features = goal_features(raw, pose, goal)
    norm.update(features)
    physical = hand.local_observations(
        {"observation": raw, "desired_goal": goal, "achieved_goal": pose}, regime, mask
    )
    local = actor.prepare_local(physical, norm)
    state = norm(features)
    torch.testing.assert_close(actor(state), actor.forward_local(local), rtol=0, atol=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        action, logp = actor.sample(state)
        torch.manual_seed(46)
        local_action, local_logp = actor.sample_local(local)
    torch.testing.assert_close(action, local_action, rtol=0, atol=0)
    torch.testing.assert_close(logp, local_logp, rtol=0, atol=0)
    assert logp.shape == (2, 3, 1)
    if mask:
        changed = state.clone()
        changed[..., 61:153] = torch.nan
        torch.testing.assert_close(actor(changed), actor(state), rtol=0, atol=0)


@pytest.mark.parametrize("topology", EDGES)
def test_costs_and_xml_action_order(hand, topology):
    actor = GraphActor(hand, topology, message_rounds=2)
    counts = actor.compute_counts()
    assert counts["total_parameters"] == sum(p.numel() for p in actor.parameters())
    assert counts["communication_scalars"] == 2 * len(EDGES[topology]) * 16 * 2
    assert counts["useful_parameters"] <= counts["total_parameters"]
    for key in ("deterministic_flops", "stochastic_flops"):
        assert counts[key] == sum(node[key] for node in counts["nodes"].values())
        assert counts[key] >= counts["useful_" + key] > 0
    with torch.no_grad():
        actor.mu.weight.zero_()
        for i, name in enumerate(AGENTS):
            node = hand.nodes[name]
            actor.mu.bias[i, 0, : len(node.action_indices)] = torch.tensor(node.action_indices) / 20
    torch.testing.assert_close(actor(torch.ones(164)), torch.tanh(torch.arange(20) / 20))


@pytest.mark.parametrize("topology", EDGES)
def test_stochastic_scale_respects_graph_and_tactile_mask(hand, topology):
    """Differentiate reparameterized actions with a constant mean to isolate the scale path."""
    actor = GraphActor(
        hand, topology, "hub_only", mask_touch=True, local_enc_dims=(8,), head_hidden_dims=(8,)
    ).double()
    with torch.no_grad():
        for weight in actor.parameters():
            weight.fill_(0.02)
        actor.mu.weight.zero_()
        actor.mu.bias.zero_()

    x = torch.full((actor.feature_dim,), 0.1, dtype=torch.double)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(57)
        jac = torch.autograd.functional.jacobian(lambda v: actor.sample(v)[0], x, vectorize=True)
    reachable = expected_adjacency(topology) | np.eye(len(AGENTS), dtype=bool)
    for i, name in enumerate(AGENTS):
        grad = jac[list(hand.nodes[name].action_indices)]
        for j, other in enumerate(AGENTS):
            node = hand.nodes[other]
            block = grad[:, list(node.qpos_indices + node.qvel_indices)]
            if reachable[i, j]:
                assert torch.all(block != 0)
            else:
                assert torch.count_nonzero(block) == 0
            assert torch.count_nonzero(grad[:, list(node.touch_indices)]) == 0
        goal = torch.cat((grad[:, hand.pose_slice], grad[:, hand.observation_dim :]), dim=-1)
        if reachable[i, AGENTS.index("palm_wrist")]:
            assert torch.all(goal != 0)
        else:
            assert torch.count_nonzero(goal) == 0


@pytest.mark.parametrize("topology", ("jacobian_mst_block", "jacobian_mst_egg", "custom"))
@pytest.mark.parametrize("obs_regime", ("shared", "hub_only"))
@pytest.mark.parametrize("spectral", (False, True))
def test_theory_graph_every_mean_scale_and_action_derivative(hand, topology, obs_regime, spectral):
    edges = [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)] if topology == "custom" else None
    actor = GraphActor(
        hand, topology, obs_regime, topology_edges=edges, msg_spectral_norm=spectral,
        local_enc_dims=(8, 8), head_hidden_dims=(8,), msg_dim=4,
    ).double()
    with torch.no_grad():
        for value in actor.parameters():
            value.fill_(0.02)
    actor.project_messages_()
    reachable = adjacency_matrix(topology, edges=edges) | np.eye(6, dtype=bool)
    x = torch.full((actor.feature_dim,), 0.1, dtype=torch.double)
    for output in (actor, lambda v: actor.distribution(v)[0], lambda v: actor.distribution(v)[1]):
        jac = torch.autograd.functional.jacobian(output, x, vectorize=True)
        for i, recipient in enumerate(AGENTS):
            rows = jac[list(hand.nodes[recipient].action_indices)]
            for j, sender in enumerate(AGENTS):
                node = hand.nodes[sender]
                block = rows[:, list(node.qpos_indices + node.qvel_indices + node.touch_indices)]
                if reachable[i, j]:
                    assert (block > 0).all()
                else:
                    assert torch.count_nonzero(block) == 0
            global_grad = torch.cat(
                (rows[:, hand.pose_slice], rows[:, hand.observation_dim:]), dim=-1
            )
            if obs_regime == "shared" or reachable[i, AGENTS.index("palm_wrist")]:
                assert (global_grad > 0).all()
            else:
                assert torch.count_nonzero(global_grad) == 0
            assert torch.count_nonzero(rows[:, hand.velocity_slice]) == 0
