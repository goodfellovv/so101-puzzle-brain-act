"""ACT outputs for wrist decisions made beside the regrasp area."""

import torch
from torch import nn

from .skill_act import SkillACT


class SideTurn(SkillACT):
    def __init__(self):
        super().__init__(1)
        self.duration = nn.Linear(self.expand.out_features, 1, bias=False)

    def forward(self, goal, x):
        z = self.decode(goal)
        lengths = self.duration(z[:, 0]).round().long().flatten()
        if len(lengths) != 1:
            raise ValueError("A single rollout is required for variable action lengths")
        n = int(lengths[0])
        if n <= 0 or n > self.length:
            raise ValueError("Invalid action length")
        u = torch.einsum("bti,oij,bj->bto", z, self.control.weight, self.sense(x))
        return u.reshape(1, -1, 6)[:, :n]


class SidePlace(SkillACT):
    def __init__(self):
        super().__init__(2)
        self.approach = nn.Linear(self.expand.out_features, 28 * 6, bias=False)

    def forward(self, goal, x):
        z = self.decode(goal)
        approach = self.approach(z[:, 0]).reshape(len(x), -1, 6)
        u = torch.einsum("bti,oij,bj->bto", z, self.control.weight, self.sense(x))
        return torch.cat([approach, u.reshape(len(x), -1, 6)[:, : self.length]], 1)
