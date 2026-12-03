"""Centralised and heterogeneous per-finger policies (Gaussian, state-conditioned)."""
from __future__ import annotations

import torch
import torch.nn as nn

from lq_env import get_partition, offsets
from analytic import in_neighbors


def mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.Tanh()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


class CentralPolicy(nn.Module):
    def __init__(self, D, hidden, partition="6agent"):
        super().__init__()
        self.D = D
        self.net = mlp(D, hidden, D)
        self.log_std = nn.Parameter(-0.5 * torch.ones(D))

    def forward(self, s):
        return self.net(s)

    def agent_params(self):
        return [nparams(self.net)]


class DecPolicy(nn.Module):
    """one small MLP per agent; optional linear message encoders along a topology"""

    def __init__(self, topo="none", k=0, hidden=32, partition="6agent"):
        super().__init__()
        self.names, self.dims = get_partition(partition)
        self.N, self.D, self.off = len(self.dims), sum(self.dims), offsets(self.dims)
        self.k = k if topo != "none" else 0
        self.nb = in_neighbors(topo, partition)
        senders = sorted({j for i in range(self.N) for j in self.nb[i]})
        self.senders = senders if self.k > 0 else []
        self.enc = nn.ModuleDict({str(j): nn.Linear(self.dims[j], self.k, bias=False) for j in self.senders})
        self.nets = nn.ModuleList()
        for i in range(self.N):
            n_in = self.dims[i] + (self.k * len(self.nb[i]) if self.k > 0 else 0)
            self.nets.append(mlp(n_in, hidden, self.dims[i]))
        self.log_std = nn.Parameter(-0.5 * torch.ones(self.D))

    def forward(self, s):
        blocks = [s[:, self.off[i]:self.off[i + 1]] for i in range(self.N)]
        msgs = {j: self.enc[str(j)](blocks[j]) for j in self.senders}
        outs = []
        for i in range(self.N):
            inp = [blocks[i]]
            if self.k > 0:
                inp += [msgs[j] for j in sorted(self.nb[i])]
            outs.append(self.nets[i](torch.cat(inp, 1)))
        return torch.cat(outs, 1)

    def agent_params(self):
        res = []
        for i in range(self.N):
            p = nparams(self.nets[i])
            if str(i) in self.enc:
                p += nparams(self.enc[str(i)])
            res.append(p)
        return res


def parse_method(method):
    """returns (kind, topo, k)"""
    if method.startswith("central"):
        return method, None, 0
    if method == "dec_none":
        return "dec", "none", 0
    # dec_anat_k2 / dec_full_k2
    _, t, k = method.split("_")
    return "dec", {"anat": "anatomical", "full": "full"}[t], int(k[1:])


def build_policy(method, partition="6agent", big_hidden=256):
    kind, topo, k = parse_method(method)
    names, dims = get_partition(partition)
    D = sum(dims)
    if kind == "central_big":
        return CentralPolicy(D, big_hidden)
    if kind == "central_small":
        target = sum(DecPolicy("none", 0, 32, partition).agent_params())
        best = min(range(4, 128), key=lambda h: abs(nparams(mlp(D, h, D)) - target))
        return CentralPolicy(D, best)
    return DecPolicy(topo, k, 32, partition)


class Critic(nn.Module):
    def __init__(self, D, n_out, hidden=128):
        super().__init__()
        self.net = mlp(D, hidden, n_out)

    def forward(self, s):
        return self.net(s)
