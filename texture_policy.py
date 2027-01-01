"""Appearance and local texture agreement in the neural placement verifier."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.placement import PatchVerifier


class TextureVerifier(PatchVerifier):
    def __init__(self, encoder):
        super().__init__(encoder)
        self.judge[0] = nn.Linear(201, 96)

    def features(self, x):
        original = super().features(x)
        texture = x[:, :6] - F.avg_pool2d(x[:, :6], 5, 1, 2, count_include_pad=False)
        a, b = texture.chunk(2, 1)
        full = self.attend(
            F.unfold(a, 20).reshape(-1, 3, 400, 25),
            b[:, :, 2:-2, 2:-2].reshape(-1, 3, 400, 1),
        )
        inner = self.attend(
            F.unfold(a[:, :, 2:-2, 2:-2], 16).reshape(-1, 3, 256, 25),
            b[:, :, 4:-4, 4:-4].reshape(-1, 3, 256, 1),
        )
        scores = torch.stack([full, inner], 1).view(-1, 2, 5, 5)
        vectors = [torch.rot90(scores, k, (2, 3)).flatten(1) for k in range(4)]
        return torch.cat([original, torch.stack(vectors, 1)], 2)
