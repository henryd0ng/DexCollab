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
