"""One learned cardinality estimate per collection, independent of part order."""

import torch
from torch import nn


class Membership(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 12))
        self.match = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 10))
        self.token = nn.Sequential(nn.Linear(20, 16), nn.SiLU(), nn.Linear(16, 1))
        self.tally = nn.Sequential(nn.Linear(4, 20), nn.SiLU(), nn.Linear(20, 5))
        self.accept = nn.Sequential(
            nn.Linear(31, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        nn.init.zeros_(self.accept[-1].weight)
        nn.init.zeros_(self.accept[-1].bias)

    def estimate(self, signals, prior):
        slots = self.encode(signals[:, :4]).unflatten(2, (-1, 4)).transpose(1, 2)
        same_view = slots.amax(3, True).expand_as(slots)
        same_part = slots.amax(2, True).expand_as(slots)
        votes = self.match(torch.cat([slots, same_view, same_part], -1))
        readings = torch.cat([votes.amax(3), votes.mean(3)], -1)
        strength = self.token(readings).squeeze(-1)
        count = self.tally(strength.sort(-1).values)
        evidence = torch.cat([votes.amax(2), votes.mean(2)], -1)
        context = torch.cat([count.softmax(-1), prior.sigmoid().sort(-1).values], -1)
        status = torch.stack([prior.sigmoid(), (prior / 10).tanh()], -1)
        x = torch.cat([evidence, status, context[:, :, None].expand(-1, -1, 4, -1)], -1)
        return prior + self.accept(x).squeeze(-1), count

    def forward(self, signals, prior):
        return self.estimate(signals, prior)[0]
