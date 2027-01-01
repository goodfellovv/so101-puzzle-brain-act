"""Additional permutation-invariant set evidence for a registered collection."""

import torch
from torch import nn


class SceneEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 8))
        self.pool = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 8))
        self.cardinality = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 5))
        self.revision = nn.Sequential(nn.Linear(17, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.revision[-1].weight)
        nn.init.zeros_(self.revision[-1].bias)

    def forward(self, signals, belief):
        x = signals[:, :4].unflatten(2, (-1, 4)).transpose(1, 2)
        z = self.encode(x)
        # Discard within-kit identity when asking whether a foreign cube is present.
        visual = self.pool(z.sort(-2).values[:, :, :, -3:].flatten(-2))
        context = visual.sort(2).values.flatten(-2)
        n = self.cardinality(context)
        p = belief.sigmoid()
        peers = torch.cat([n, n.softmax(-1), p.sort(-1).values], -1)
        own = torch.stack([p, (belief / 10).tanh(), p * (1 - p)], -1)
        tokens = torch.cat([own, peers[:, :, None].expand(-1, -1, 4, -1)], -1)
        return self.revision(tokens).squeeze(-1), n


class Occupancy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.module = SceneEvidence()

    def estimate(self, signals, prior):
        belief = self.base(signals, prior)
        shift, count = self.module(signals, belief)
        return belief + shift, count, shift

    def forward(self, signals, prior):
        return self.estimate(signals, prior)[0]
