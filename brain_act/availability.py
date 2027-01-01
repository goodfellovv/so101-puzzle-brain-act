"""ACT visual evidence for a retrieval or an empty-hand withdrawal."""

import torch
from torch import nn


class Visibility(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(26, 32), nn.SiLU(), nn.Linear(32, 16))
        self.pool = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 12))
        self.head = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, signals):
        x = self.encode(signals)
        rivals = x.amax(1, True).expand_as(x)
        alternatives = x.amax(2, True).expand_as(x)
        h = self.pool(torch.cat([x, rivals, alternatives], -1))
        return self.head(torch.cat([h.amax(2), h.mean(2)], -1))


class Approval(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 10))

    def forward(self, candidate, evidence):
        return self.vote(torch.cat([candidate, evidence], dim=-1))


class AnyVisible(Visibility):
    """Evaluate support for a kit shared by all four target parts."""

    def forward(self, signals):
        x = self.encode(signals)
        rivals = x.amax(1, True).expand_as(x)
        alternatives = x.amax(2, True).expand_as(x)
        h = self.pool(torch.cat([x, rivals, alternatives], -1)).flatten(1, 2)
        logits = self.head(torch.cat([h.amax(1), h.mean(1)], -1))
        return logits[:, None, :].expand(-1, 4, -1)
