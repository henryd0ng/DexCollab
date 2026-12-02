"""Goal-conditioned centralized actor and twin critics for the official Shadow Hand."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def goal_features(raw, achieved, goal):
    """Append the desired goal and the official signed relative orientation (w, x, y, z)."""
    aw, av = achieved[..., 3:4], achieved[..., 4:7]
    gw, gv = goal[..., 3:4], goal[..., 4:7]
    # Hamilton product of achieved orientation and conjugate of desired orientation.
    scalar = aw * gw + (av * gv).sum(dim=-1, keepdim=True)
    vector = gw * av - aw * gv - torch.linalg.cross(av, gv, dim=-1)
    return torch.cat((raw, goal, scalar, vector), dim=-1)


class RunningMeanStd(nn.Module):
    """Per-feature training moments, with frozen statistics during forward/evaluation."""

    def __init__(self, dim, clip=5.0, std_floor=0.01):
        super().__init__()
        self.clip = clip
        self.std_floor = std_floor
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float64))
        # Cached FP32 statistics for both collection and repeated replay updates.
        self.register_buffer("offset", torch.zeros(dim))
        self.register_buffer("inv_std", torch.ones(dim))

    @torch.no_grad()
    def update(self, x):
        if x.shape[-1] != self.mean.numel():
            raise ValueError("Observation dimension differs from running statistics")
        values = x.reshape(-1, x.shape[-1]).to(self.mean)
        if not len(values):
            return
        batch_var, batch_mean = torch.var_mean(values, dim=0, correction=0)
        total = self.count + len(values)
        fraction = len(values) / total
        delta = batch_mean - self.mean
        merged_var = (
            self.var * (self.count / total)
            + (batch_var + delta.square() * (self.count / total)) * fraction
        )
        self.var.copy_(merged_var)
        self.mean.add_(delta * fraction)
        self.count.copy_(total)
        self.offset.copy_(self.mean)
        self.inv_std.copy_(self.var.sqrt().clamp_min(self.std_floor).reciprocal())

    def forward(self, x):
        return ((x - self.offset) * self.inv_std).clamp(-self.clip, self.clip)


def _hidden_layers(input_dim, widths):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    return layers, input_dim


class MonolithicActor(nn.Module):
    """Independent normal actions conditioned on the full observation, squashed by tanh."""

    def __init__(self, obs_dim, action_dim, hidden_dims):
        super().__init__()
        layers, width = _hidden_layers(obs_dim, hidden_dims)
        self.trunk = nn.Sequential(*layers)
        self.mu = nn.Linear(width, action_dim)
        self.log_std = nn.Linear(width, action_dim)
        nn.init.uniform_(self.mu.weight, -0.003, 0.003)
        nn.init.zeros_(self.mu.bias)
        nn.init.uniform_(self.log_std.weight, -0.003, 0.003)
        nn.init.constant_(self.log_std.bias, -1.0)

    def forward(self, x):
        return self.mu(self.trunk(x)).tanh()

    def sample(self, x):
        hidden = self.trunk(x)
        mean = self.mu(hidden)
        log_std = self.log_std(hidden).clamp(-5.0, 2.0)
        noise = torch.randn_like(mean)
        raw_action = mean + noise * log_std.exp()
        log_normal = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        # This form stays finite even when floating-point tanh rounds to +/-1.
        log_jacobian = 2 * (math.log(2) - raw_action - F.softplus(-2 * raw_action))
        return raw_action.tanh(), (log_normal - log_jacobian).sum(dim=-1, keepdim=True)


class TwinQCritic(nn.Module):
    """Two independently parameterized Q estimates on the full state and joint action."""

    def __init__(self, obs_dim, action_dim, hidden_dims):
        super().__init__()

        def make_q():
            layers, width = _hidden_layers(obs_dim + action_dim, hidden_dims)
            return nn.Sequential(*layers, nn.Linear(width, 1))

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, x, action):
        inputs = torch.cat((x, action), dim=-1)
        return self.q1(inputs), self.q2(inputs)
