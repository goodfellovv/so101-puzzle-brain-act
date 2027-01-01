"""Simultaneous visual fragment competition with a learned rejection logit."""

import torch
from torch import nn


class FragmentReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 16))
        self.propose = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 12))
        self.judge = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 2))
        self.refine = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    @staticmethod
    def context(z):
        a = z.amax(2, keepdim=True).expand_as(z)
        b = z.amax(3, keepdim=True).expand_as(z)
        return torch.cat([z, a, b], -1)

    def estimate(self, signals, prior):
        tokens = self.encode(signals[:, :4]).unflatten(2, (-1, 4)).transpose(1, 2)
        hidden = self.propose(self.context(tokens))
        identity, unknown = self.judge(self.context(hidden)).unbind(-1)
        classes = torch.cat([identity, unknown.amax(3, keepdim=True)], 3)
        assignment = classes.softmax(-1)
        attention = assignment[:, :, :, :4]
        absent = assignment[:, :, :, 4]
        evidence = torch.cat(
            [hidden.amax(2), (hidden * attention[..., None]).sum(2)], -1
        )
        confidence = torch.stack(
            [attention.amax(2), attention.sum(2), prior.sigmoid(), (prior / 10).tanh()],
            -1,
        )
        unmatched = absent.sort(-1).values[:, :, None].expand(-1, -1, 4, -1)
        update = self.refine(torch.cat([evidence, confidence, unmatched], -1)).squeeze(
            -1
        )
        return prior + update, classes

    def forward(self, signals, prior):
        return self.estimate(signals, prior)[0]
