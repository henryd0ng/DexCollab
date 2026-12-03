"""Finger -> agent partition for the Shadow Hand (matched by actuator & joint NAME, never raw index)."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

# 20 actuated DoFs (robot0:A_<joint>)
PARTITION_6: Dict[str, List[str]] = {
    "Thumb": ["THJ4", "THJ3", "THJ2", "THJ1", "THJ0"],      # 5 DoF
    "Index": ["FFJ3", "FFJ2", "FFJ1"],                      # 3 DoF
    "Middle": ["MFJ3", "MFJ2", "MFJ1"],                     # 3 DoF
    "Ring": ["RFJ3", "RFJ2", "RFJ1"],                       # 3 DoF
    "Little": ["LFJ4", "LFJ3", "LFJ2", "LFJ1"],             # 4 DoF
    "Wrist": ["WRJ1", "WRJ0"],                              # 2 DoF
}

# 24 kinematic joints (including coupled distal joints FFJ0/MFJ0/RFJ0/LFJ0)
JOINT_PARTITION_6: Dict[str, List[str]] = {
    "Thumb": ["THJ4", "THJ3", "THJ2", "THJ1", "THJ0"],      # 5 joints
    "Index": ["FFJ3", "FFJ2", "FFJ1", "FFJ0"],              # 4 joints
    "Middle": ["MFJ3", "MFJ2", "MFJ1", "MFJ0"],             # 4 joints
    "Ring": ["RFJ3", "RFJ2", "RFJ1", "RFJ0"],               # 4 joints
    "Little": ["LFJ4", "LFJ3", "LFJ2", "LFJ1", "LFJ0"],     # 5 joints
    "Wrist": ["WRJ1", "WRJ0"],                              # 2 joints
}

# Fingertip index inside HandReach achieved_goal / desired_goal
# FINGERTIP_SITE_NAMES = ['robot0:S_fftip', 'robot0:S_mftip', 'robot0:S_rftip', 'robot0:S_lftip', 'robot0:S_thtip']
TIP_INDEX_6: Dict[str, List[int]] = {
    "Thumb": [4],
    "Index": [0],
    "Middle": [1],
    "Ring": [2],
    "Little": [3],
    "Wrist": [],
}

# User's original 5-agent split: Little + Wrist merged (6 DoF)
PARTITION_5: Dict[str, List[str]] = {k: v for k, v in PARTITION_6.items() if k not in ("Little", "Wrist")}
PARTITION_5["Little+Wrist"] = PARTITION_6["Little"] + PARTITION_6["Wrist"]

JOINT_PARTITION_5: Dict[str, List[str]] = {k: v for k, v in JOINT_PARTITION_6.items() if k not in ("Little", "Wrist")}
JOINT_PARTITION_5["Little+Wrist"] = JOINT_PARTITION_6["Little"] + JOINT_PARTITION_6["Wrist"]

TIP_INDEX_5: Dict[str, List[int]] = {k: v for k, v in TIP_INDEX_6.items() if k not in ("Little", "Wrist")}
TIP_INDEX_5["Little+Wrist"] = [3]

UNDIRECTED_ANAT: List[Tuple[str, str]] = [
    ("Thumb", "Index"),
    ("Thumb", "Middle"),
    ("Thumb", "Ring"),
    ("Thumb", "Little"),
    ("Index", "Middle"),
    ("Middle", "Ring"),
    ("Ring", "Little"),
]


def get_partition_dicts(partition: str = "6agent"):
    if partition == "6agent":
        return PARTITION_6, JOINT_PARTITION_6, TIP_INDEX_6
    if partition == "5agent":
        return PARTITION_5, JOINT_PARTITION_5, TIP_INDEX_5
    raise ValueError(f"Unknown partition: {partition}")


def indices_from_names(actuator_names: List[str], partition: Dict[str, List[str]]) -> Dict[str, List[int]]:
    """actuator_names: list like ['robot0:A_WRJ1', ...] -> {agent: [action indices]}"""
    short = [n.split("A_")[-1] for n in actuator_names]
    return {agent: [short.index(j) for j in joints] for agent, joints in partition.items()}


def joint_indices_from_names(joint_names: List[str], joint_partition: Dict[str, List[str]]) -> Dict[str, List[int]]:
    """joint_names: list like ['robot0:WRJ1', ...] -> {agent: [qpos/qvel indices]}"""
    robot_joints = [n for n in joint_names if n.startswith("robot0:")]
    short = [n.split("robot0:")[-1] for n in robot_joints]
    return {agent: [short.index(j) for j in joints] for agent, joints in joint_partition.items()}


def _agent_idx(names: List[str], key: str) -> int:
    for i, n in enumerate(names):
        if key in n:
            return i
    raise KeyError(key)


def in_neighbors(topo: str, partition: str = "6agent") -> List[List[int]]:
    """Returns sorted list of incoming neighbor indices j -> i for each agent i."""
    act_part, _, _ = get_partition_dicts(partition)
    names = list(act_part.keys())
    N = len(names)
    nb: List[Set[int]] = [set() for _ in range(N)]
    if topo == "none":
        return [[] for _ in range(N)]
    if topo == "full":
        return [sorted(set(range(N)) - {i}) for i in range(N)]
    if topo == "anatomical":
        for a, b in UNDIRECTED_ANAT:
            ia, ib = _agent_idx(names, a), _agent_idx(names, b)
            if ia != ib:
                nb[ia].add(ib)
                nb[ib].add(ia)
        iw = _agent_idx(names, "Wrist")
        for i in range(N):
            if i != iw:
                nb[i].add(iw)
        return [sorted(s) for s in nb]
    raise ValueError(f"Unknown topology: {topo}")


def directed_edges(topo: str, partition: str = "6agent") -> List[Tuple[int, int]]:
    """Returns list of (sender j, receiver i) directed edges."""
    nbs = in_neighbors(topo, partition)
    edges = []
    for i, js in enumerate(nbs):
        for j in js:
            edges.append((j, i))
    return edges
