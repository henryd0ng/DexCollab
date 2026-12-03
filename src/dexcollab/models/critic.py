"""Centralized training-time twin Q critics shared by all actor topologies."""

import torch
from torch import nn


class TwinQCritic(nn.Module):
    """Two independently parameterized Q estimates on the full state and joint action."""

    def __init__(self, obs_dim, action_dim, hidden_dims):
        super().__init__()

        def make_q():
            width = obs_dim + action_dim
            layers = []
            for size in hidden_dims:
                layers.extend((nn.Linear(width, size), nn.ReLU()))
                width = size
            return nn.Sequential(*layers, nn.Linear(width, 1))

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, x, action):
        inputs = torch.cat((x, action), dim=-1)
        return self.q1(inputs), self.q2(inputs)
