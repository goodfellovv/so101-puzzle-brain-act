"""Learned spatial context of the wrist query, inside the ACT visual encoder."""

import torch
from torch import nn
from torch.nn import functional as F


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Sequential(
            nn.LayerNorm(576), nn.Linear(576, 20), nn.SiLU()
        )
        self.mix = nn.Sequential(nn.Linear(28, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, z, query, initial):
        location = (query[:, :2] - 79.5) / 40
        inputs = torch.cat([self.appearance(z), location, query[:, 2:], initial], 1)
        return self.mix(inputs) + initial


class Multiple(nn.ModuleList):
    def forward(self, *args):
        return torch.stack([head(*args) for head in self]).mean(0)


class ContextFocus(nn.Module):
    """Reuse the frozen local CNN and refine the same query across appearances."""

    def __init__(self, base, weights):
        super().__init__()
        self.read = base.read
        self.decode = base.decode
        self.branches = Multiple([Spatial() for _ in range(4)])
        self.branches.load_state_dict(weights, assign=True)

    def forward(self, rgb, query):
        features = self.read(rgb)
        axis = query[:, 2:]
        decoded = self.decode(torch.cat([features, axis], 1)) + F.pad(axis, (2, 0))
        return self.branches(features, query, decoded)
