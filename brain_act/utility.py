"""Permutation-equivariant projection from visual confidence into task value."""

import torch
from torch import nn


class Confidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(
            nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 12), nn.SiLU(), nn.Linear(12, 1)
        )
        self.own = nn.Linear(1, 1)
        nn.init.constant_(self.own.weight, 9.0)
        nn.init.constant_(self.own.bias, -4.5)
        nn.init.zeros_(self.vote[-1].weight)
        nn.init.zeros_(self.vote[-1].bias)

    def forward(self, p):
        own = p.unsqueeze(-1)
        group = p.sort(-1).values.unsqueeze(-2).expand(*p.shape, 4)
        return (self.own(own) + self.vote(torch.cat([own, group], -1))).squeeze(-1)


class CalibratedValue(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.confidence = Confidence()

    def forward(self, observations, hidden):
        presence = self.confidence(observations[..., 3]).sigmoid()
        return self.base(
            torch.cat([observations[..., :3], presence[..., None]], -1), hidden
        )
