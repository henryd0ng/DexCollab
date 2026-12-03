"""Closed-form optimal linear policies under information structures."""
from __future__ import annotations

import numpy as np

from lq_env import get_partition, offsets, make_matrices

UNDIRECTED = [("Thumb", "Index"), ("Thumb", "Middle"), ("Thumb", "Ring"), ("Thumb", "Little"),
              ("Index", "Middle"), ("Middle", "Ring"), ("Ring", "Little")]


def _idx(names, key):
    """index of agent that contains finger/joint `key` (handles merged Little+Wrist)"""
    for i, n in enumerate(names):
        if key in n:
            return i
    raise KeyError(key)


def in_neighbors(topo, partition="6agent"):
    """list of sets: in_nb[i] = agents j != i whose observation s_j reaches agent i."""
    names, _ = get_partition(partition)
    N = len(names)
    nb = [set() for _ in range(N)]
    if topo == "none":
        return nb
    if topo == "full":
        return [set(range(N)) - {i} for i in range(N)]
    if topo == "anatomical":
        for a, b in UNDIRECTED:
            ia, ib = _idx(names, a), _idx(names, b)
            if ia != ib:
                nb[ia].add(ib)
                nb[ib].add(ia)
        iw = _idx(names, "Wrist")
        for i in range(N):  # wrist broadcasts to everyone else
            if i != iw:
                nb[i].add(iw)
        return nb
    raise ValueError(topo)


def n_directed_edges(topo, partition="6agent"):
    return sum(len(s) for s in in_neighbors(topo, partition))


def optimal_central(kappa, D=20):
    W, U = make_matrices(D)
    I = np.eye(D)
    return np.linalg.solve(I + kappa * W.T @ W, I + kappa * W.T @ U)


def f_of_K(K, kappa, D=20):
    W, U = make_matrices(D)
    I = np.eye(D)
    return np.sum((K - I) ** 2) + kappa * np.sum((W @ K - U) ** 2)


def f_zero(kappa, D=20):
    W, U = make_matrices(D)
    return D + kappa * np.sum(U ** 2)


def optimal_masked(kappa, topo, partition="6agent"):
    names, dims = get_partition(partition)
    D = sum(dims)
    off = offsets(dims)
    W, U = make_matrices(D)
    nb = in_neighbors(topo, partition)
    mask = np.zeros((D, D), dtype=bool)  # mask[row=output dim, col=input dim]
    for i in range(len(dims)):
        for j in set(nb[i]) | {i}:
            mask[off[i]:off[i + 1], off[j]:off[j + 1]] = True
    A = np.vstack([np.eye(D * D), np.sqrt(kappa) * np.kron(np.eye(D), W)])  # acts on vec_F(K)
    b = np.concatenate([np.eye(D).flatten(order="F"), np.sqrt(kappa) * U.flatten(order="F")])
    sel = mask.flatten(order="F")
    x, *_ = np.linalg.lstsq(A[:, sel], b, rcond=None)
    K = np.zeros(D * D)
    K[sel] = x
    K = K.reshape((D, D), order="F")
    return K, f_of_K(K, kappa, D)


def regret_norm(f, kappa, D=20):
    fs = f_of_K(optimal_central(kappa, D), kappa, D)
    return (f - fs) / (f_zero(kappa, D) - fs)


if __name__ == "__main__":
    for kp in [0.01, 0.1, 1, 10, 100]:
        Ks = optimal_central(kp)
        fs = f_of_K(Ks, kp)
        _, ff = optimal_masked(kp, "full")
        assert abs(ff - fs) < 1e-6, (kp, ff, fs)
        Kf, _ = optimal_masked(kp, "full")
        assert np.abs(Kf - Ks).max() < 1e-6
        r = [regret_norm(optimal_masked(kp, t)[1], kp) for t in ["none", "anatomical", "full"]]
        print(kp, "regret none/anat/full", r)
    print("anat directed edges", n_directed_edges("anatomical"), "full", n_directed_edges("full"))
    print("analytic self-test OK")
