"""Static Shadow Hand communication graphs and one synchronous message exchange."""

from functools import lru_cache
from operator import index
from pathlib import Path

import numpy as np
import torch
import yaml

from dexcollab.envs.inspect_model import AGENTS

_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "shadow_hand.yaml"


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


def adjacency_matrix(name: str) -> np.ndarray:
    """Return a boolean 6 × 6 matrix in anatomical node order, with no self-edges."""
    try:
        return _configured_graphs()[name].copy()
    except KeyError as exc:
        raise ValueError(f"Unknown communication topology: {name}") from exc


def edge_count(name: str) -> int:
    """Count undirected links, once each."""
    return int(adjacency_matrix(name).sum()) // 2


def communication_scalars(name: str, msg_dim: int, rounds: int = 1) -> int:
    """Scalar transmissions per control step, counting both directions of every link."""
    msg_dim, rounds = index(msg_dim), index(rounds)
    if msg_dim < 1 or rounds < 0:
        raise ValueError("Message width must be positive and rounds nonnegative")
    return 2 * edge_count(name) * msg_dim * rounds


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
