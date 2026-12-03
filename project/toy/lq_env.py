"""Coupled LQ contextual-bandit toy model of a 5-finger + wrist hand network.

cost(s, a) = ||a - s||^2 + kappa * ||W a - U s||^2
Agent i observes only its own block s_i and controls only its own block a_i.
"""
from __future__ import annotations

import numpy as np
import torch

NAMES6 = ["Thumb", "Index", "Middle", "Ring", "Little", "Wrist"]
DIMS6 = [5, 3, 3, 3, 4, 2]
NAMES5 = ["Thumb", "Index", "Middle", "Ring", "Little+Wrist"]
DIMS5 = [5, 3, 3, 3, 6]
M_COUPLE = 3  # coupling dimension (analogue of a 3-D object pose)


def get_partition(partition="6agent"):
    if partition == "6agent":
        return list(NAMES6), list(DIMS6)
    if partition == "5agent":
        return list(NAMES5), list(DIMS5)
    raise ValueError(partition)


def offsets(dims):
    o = [0]
    for d in dims:
        o.append(o[-1] + d)
    return o


def make_matrices(D=20, m=M_COUPLE, seed=0):
    rng = np.random.RandomState(seed)
    W = rng.randn(m, D) / np.sqrt(D)
    U = rng.randn(m, D) / np.sqrt(D)
    W[:, :5] *= 2.0  # thumb columns: strongest coupling (opposition)
    return W, U


class Problem:
    def __init__(self, kappa, partition="6agent"):
        self.kappa = float(kappa)
        self.names, self.dims = get_partition(partition)
        self.N = len(self.dims)
        self.D = sum(self.dims)
        self.off = offsets(self.dims)
        self.W, self.U = make_matrices(self.D)
        self.Wt = torch.tensor(self.W, dtype=torch.float32)
        self.Ut = torch.tensor(self.U, dtype=torch.float32)

    # ---- torch (batched) ----
    def coupling(self, s, a):
        """per-sample kappa*||Wa-Us||^2, shape (B,)"""
        r = a @ self.Wt.T - s @ self.Ut.T
        return self.kappa * (r ** 2).sum(1)

    def track_per_agent(self, s, a):
        """(B,N) of ||a_i - s_i||^2"""
        e = (a - s) ** 2
        return torch.stack([e[:, self.off[i]:self.off[i + 1]].sum(1) for i in range(self.N)], 1)

    def cost(self, s, a):
        return ((a - s) ** 2).sum(1) + self.coupling(s, a)

    def rewards(self, s, a, eps):
        """returns total reward (B,), per-agent decomposed reward (B,N)"""
        cpl = self.coupling(s, a)
        trk = self.track_per_agent(s, a)
        total = -(trk.sum(1) + cpl) + eps
        per = -(trk + cpl[:, None]) + eps[:, None]
        return total, per
