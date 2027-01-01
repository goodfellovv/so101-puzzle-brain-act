"""Learned joint comparison of local picture evidence and cell confidence."""

import torch
from torch import nn


class Relations(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.LayerNorm(25), nn.Linear(25, 12), nn.SiLU(), nn.Linear(12, 10)
        )
        self.mix = nn.Sequential(
            nn.Linear(6 * 10, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.quality = nn.Linear(24, 1)
        self.classify = nn.Linear(24, 4)
        self.weight = nn.Parameter(torch.tensor([0.75]))

    def forward(self, x, history):
        z = self.encode(x[..., :150].unflatten(-1, (6, 25))).flatten(-2)
        h = self.mix(z)
        return self.weight * history + self.quality(h), h


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, code):
        vote = self.gate((code * 0.25).tanh())
        adjusted = torch.lerp(code[..., 0:1], code[..., 1:2], vote[..., 0:1].sigmoid())
        return adjusted + vote[..., 1:2]


class Mixture(nn.Module):
    def __init__(self, base, student, fuse):
        super().__init__()
        self.base = base
        self.student = student
        self.fuse = fuse

    def evidence(self, x):
        old = self.base(x)
        new, h = self.student(x, old)
        return torch.cat([old, new, self.student.classify(h)], -1)

    def forward(self, x):
        return self.fuse(self.evidence(x))
