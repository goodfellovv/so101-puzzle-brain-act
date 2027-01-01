"""Neural proposal to revisit the tabletop from consecutive overhead RGBs."""

import torch
from torch import nn


class Change(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(9, 12, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, 1, 1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2))

    @staticmethod
    def snapshot(top):
        return top[:, :, 1::4, 1::4]

    def forward(self, prior, current):
        d = current - prior
        z = self.encode(torch.cat([current - 0.5, d * 3, d.abs() * 3], 1)).flatten(2)
        return self.head(torch.cat([z.amax(2), z.mean(2)], -1))
