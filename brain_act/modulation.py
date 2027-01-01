"""Location-dependent visual channels for the ACT grasp encoder."""

import torch
from torch import nn
from torch.nn import functional as F


class Modulation(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Sequential(
            nn.LayerNorm(576), nn.Linear(576, 48), nn.SiLU(), nn.Dropout(0.08)
        )
        self.context = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 96))
        self.mix = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, x, query, decoded, base):
        ctx = torch.cat([(query[:, :2] - 79.5) / 40, query[:, 2:], decoded, base], 1)
        scale, shift = self.context(ctx).chunk(2, dim=-1)
        features = self.appearance(x) * (1 + scale.tanh()) + shift
        return base + F.pad(self.mix(torch.cat([features, ctx], 1)), (0, 2))
