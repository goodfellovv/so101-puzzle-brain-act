"""Alternative top policy with learned scores for dependencies among the four slots."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.pixel import mlp


class Order(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 4)
        )
        self.select = mlp(4 * 4 + 8, 64, 5)
        self.goal = mlp(6 + 5, 48, 4 + 6 + 4)

    def scores(self, xy, status):
        z = self.encode((xy - 80) / 32).sigmoid()
        return self.select(torch.cat([z.flatten(1), status], 1))

    def forward(self, xy, status, face):
        score = self.scores(xy, status)
        request = F.one_hot(score.argmax(1), 5).float()
        return torch.cat([score, self.goal(torch.cat([request, face], 1))], 1)
