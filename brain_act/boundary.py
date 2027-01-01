"""Learned fusion of overlapping convolutional features at the edge of the wrist view."""

import torch
from torch import nn
from torch.nn import functional as F


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(
            nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 6)
        )
        self.residual = nn.Linear(15, 5)
        with torch.no_grad():
            self.residual.weight.zero_()
            self.residual.bias.zero_()

    def forward(self, x):
        original = x[..., -5:]
        z = self.vote(x)
        gate = z[..., 5:].sigmoid()
        new = self.residual(x) + z[..., :5]
        return original * (1 - gate) + new * gate


class Margin(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x):
        fields = self.encoder(F.pad(x, (8, 0, 0, 0), mode="replicate"))
        values = fields[..., :3].permute(0, 2, 3, 1).flatten(2)
        margin = self.head(values).transpose(1, 2).unsqueeze(-1)
        return torch.cat([margin, fields[..., 3:]], -1)
