"""Static Shadow Hand communication graphs and one synchronous message exchange."""

import json
from functools import lru_cache
from operator import index
from pathlib import Path

import numpy as np
import torch
import yaml

from dexcollab.envs.inspect_model import AGENTS

_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "shadow_hand.yaml"
_THEORY = Path(__file__).resolve().parents[3] / "results" / "logs" / "t1_jacobian_topology.json"
_DERIVED_TASKS = {"jacobian_mst_block": "BlockRotateZ", "jacobian_mst_egg": "EggRotate"}


@lru_cache(maxsize=1)
def _configured_graphs():
    with _CONFIG.open() as stream:
        config = yaml.safe_load(stream)
    if tuple(config["agents"]["names"]) != AGENTS:
        raise ValueError("Graph node order differs from the anatomical partition")
    graphs = {}
    for name, edges in config["topologies"].items():
        adjacency = np.zeros((len(AGENTS), len(AGENTS)), dtype=bool)
        for first, second in edges:
            i, j = AGENTS.index(first), AGENTS.index(second)
            if i == j or adjacency[i, j]:
                raise ValueError(f"Self-loop or duplicate edge in {name}: {first}, {second}")
            adjacency[i, j] = adjacency[j, i] = True
        graphs[name] = adjacency
    return graphs


def _five_edge_tree(edges):
    """Validate custom topology endpoints, unique links, edge budget and connectivity."""
    links = np.zeros((len(AGENTS), len(AGENTS)), dtype=bool)
    for edge in edges:
        if len(edge) != 2:
            raise ValueError("Each custom edge requires two anatomical endpoints")
        nodes = []
        for endpoint in edge:
            if isinstance(endpoint, str):
                endpoint = AGENTS.index(endpoint)
            try:
                endpoint = index(endpoint)
            except TypeError as exc:
                raise ValueError("Custom endpoints must be anatomical names or indices") from exc
            if not 0 <= endpoint < len(AGENTS):
                raise ValueError("Custom edge endpoint outside the six anatomical nodes")
            nodes.append(endpoint)
        i, j = nodes
        if i == j or links[i, j]:
            raise ValueError("Custom graphs cannot contain self-loops or duplicate edges")
        links[i, j] = links[j, i] = True
    if int(links.sum()) != 10:
        raise ValueError("Custom topology must contain exactly five undirected edges")
    reachable = np.linalg.matrix_power(np.eye(len(AGENTS), dtype=int) + links, len(AGENTS) - 1)
    if not (reachable > 0).all():
        raise ValueError("Custom five-edge topology must connect all six nodes")
    return links


def adjacency_matrix(name: str, *, edges=None) -> np.ndarray:
    """Return a boolean 6 × 6 matrix in anatomical node order, with no self-edges.

    Explicit ``edges`` persist a custom five-edge tree in checkpoint architecture.
    They take precedence over named calibration lookup so deployment does not need
    the calibration file. Named MSTs otherwise read only T1's primary selection.
    """
    if edges is not None:
        return _five_edge_tree(edges)
    if name in _DERIVED_TASKS:
        report = json.loads(_THEORY.read_text())
        if tuple(report["node_order"]) != AGENTS:
            raise ValueError("T1 topology node order differs from the anatomical partition")
        return _five_edge_tree(report["tasks"][_DERIVED_TASKS[name]]["jacobian_mst"]["edges"])
    try:
        return _configured_graphs()[name].copy()
    except KeyError as exc:
        raise ValueError(f"Unknown communication topology: {name}") from exc


def edge_count(name: str, *, edges=None) -> int:
    """Count undirected links, once each."""
    return int(adjacency_matrix(name, edges=edges).sum()) // 2


def communication_scalars(name: str, msg_dim: int, rounds: int = 1, *, edges=None) -> int:
    """Scalar transmissions per control step, counting both directions of every link."""
    msg_dim, rounds = index(msg_dim), index(rounds)
    if msg_dim < 1 or rounds < 0:
        raise ValueError("Message width must be positive and rounds nonnegative")
    return 2 * edge_count(name, edges=edges) * msg_dim * rounds


def neighbor_mean(messages: torch.Tensor, adjacency) -> torch.Tensor:
    """Route (..., 6, width) sender messages along active edges for one round.

    Row i of adjacency contains the allowed senders for receiver i. Isolated
    receivers get zero. All recipients consume the same pre-round messages.
    """
    links = torch.as_tensor(adjacency, device=messages.device)
    n = len(AGENTS)
    if links.shape != (n, n) or links.dtype != torch.bool:
        raise ValueError("Expected a 6 × 6 boolean adjacency matrix")
    if messages.ndim < 2 or messages.shape[-2] != n:
        raise ValueError("Expected messages of shape (..., 6, width)")
    recipients, senders = links.nonzero(as_tuple=True)
    incoming = torch.zeros_like(messages).index_add(
        -2, recipients, messages.index_select(-2, senders)
    )
    degree = links.sum(dim=-1, keepdim=True).clamp_min(1)
    return incoming / degree
