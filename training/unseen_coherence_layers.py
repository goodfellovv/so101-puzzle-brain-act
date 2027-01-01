"""Soft specialization of wrist embeddings, shared across illustration sets."""

import torch
from torch import nn

from brain_act.pointing import Multiple, Spatial


class ContextGate(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, query, initial):
        x = torch.cat([(query[:, :2] - 79.5) / 40, query[:, 2:], initial], 1)
        return super().forward(x)


class Compound(nn.Module):
    def __init__(self, base, extra, weights):
        super().__init__()
        self.general = base
        self.special = Multiple([Spatial() for _ in range(4)])
        self.special.load_state_dict(extra, assign=True)
        self.gate = ContextGate()
        self.gate.load_state_dict(weights, assign=True)

    def forward(self, features, query, initial):
        preference = self.gate(query, initial).sigmoid()
        return torch.lerp(
            self.general(features, query, initial),
            self.special(features, query, initial),
            preference,
        )
