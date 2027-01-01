"""Neural feedback for persistent resistance during grasping."""

import torch
from torch import nn


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
        self.memory = nn.GRU(16, 12, batch_first=True)
        self.score = nn.Linear(12, 2)

    def forward(self, target, previous, q, h=None):
        error = (target - q).abs()
        speed = (q - previous).abs()
        channels = torch.stack(
            [
                error[..., :5].amax(-1),
                speed[..., :5].amax(-1),
                error[..., 5],
                speed[..., 5],
            ],
            -1,
        )
        features = torch.cat(
            [(channels * 1000).asinh(), q[..., 5:], target[..., 5:]], -1
        )
        state, memory = self.memory(self.encode(features), h)
        return self.score(state), memory


class Revision(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(nn.Linear(22, 48), nn.SiLU(), nn.Linear(48, 12))

    def forward(self, previous, candidate, refresh, resistance):
        x = torch.cat([previous, candidate, refresh, resistance], 1)
        return self.vote(x).split([10, 2], 1)
