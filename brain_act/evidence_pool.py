"""Neural fusion of fragment evidence at two attention widths."""

import torch
from torch import nn


class EvidencePool(nn.Module):
    """Use the same weights for every query, kit and ordering of visible pieces."""

    def __init__(self):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(4, 8), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 2))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, logits):
        evidence = torch.cat([(0.12 * logits).tanh(), logits.sigmoid()], -1)
        h = self.token(evidence)
        peak = h.amax(-2, keepdim=True).expand_as(h)
        mean = h.mean(-2, keepdim=True).expand_as(h)
        alpha, bias = self.mix(torch.cat([h, peak, mean], -1)).unbind(-1)
        a, b = logits.unbind(-1)
        return torch.lerp(a, b, alpha.sigmoid()) + bias
