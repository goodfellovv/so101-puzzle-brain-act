"""Location-dependent visual channels for the ACT grasp encoder."""

import torch
from torch import nn
from torch.nn import functional as F


class Modulation(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Sequential(
            nn.LayerNorm(576), nn.Linear(576, 48), nn.SiLU(), nn.Dropout(0.08)
        )
        self.context = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 96))
        self.mix = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, x, query, decoded, base):
        ctx = torch.cat([(query[:, :2] - 79.5) / 40, query[:, 2:], decoded, base], 1)
        scale, shift = self.context(ctx).chunk(2, dim=-1)
        features = self.appearance(x) * (1 + scale.tanh()) + shift
        return base + F.pad(self.mix(torch.cat([features, ctx], 1)), (0, 2))


class ModulatedFocus(nn.Module):
    """Refine the original ACT visual tokens with a learned image-dependent gate."""

    def __init__(self, base, state):
        from brain_act.pointing import Multiple

        super().__init__()
        self.read = base.read
        self.decode = base.decode
        self.branches = base.branches
        self.experts = Multiple([Modulation() for _ in range(3)])
        self.experts.load_state_dict(state, assign=True)

    def refine(self, x, query, decoded, base):
        # The ensemble predicts translation only. Keep the original rotation
        # features bitwise, avoiding the rounding in mean([a, a, a]).
        features = self.experts(x, query, decoded, base)
        return torch.cat([features[:, :2], base[:, 2:]], -1)

    def forward(self, rgb, query):
        x = self.read(rgb)
        axis = query[:, 2:]
        decoded = self.decode(torch.cat([x, axis], 1)) + F.pad(axis, (2, 0))
        base = self.branches(x, query, decoded)
        return self.refine(x, query, decoded, base)
