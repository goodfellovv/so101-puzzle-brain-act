"""Neural placement judgement using shared appearance features and patch affinities."""

import torch
from torch import nn
from torch.nn import functional as F

import grip_fusion


class PatchVerifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.judge = nn.Sequential(
            nn.Linear(151, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    @staticmethod
    def attend(q, k):
        a = q - q.mean(2, keepdim=True)
        b = k - k.mean(2, keepdim=True)
        a = F.normalize(a.flatten(1, 2), dim=1, eps=0.01)
        b = F.normalize(b.flatten(1, 2), dim=1, eps=0.01)
        return (a * b).sum(1)

    def features(self, x):
        a, b = x[:, :3], x[:, 3:6]
        views = F.unfold(a, 20).reshape(-1, 3, 400, 25)
        ref = b[:, :, 2:-2, 2:-2].reshape(-1, 3, 400, 1)
        full = self.attend(views, ref)
        inner = self.attend(
            F.unfold(a[:, :, 2:-2, 2:-2], 16).reshape(-1, 3, 256, 25),
            b[:, :, 4:-4, 4:-4].reshape(-1, 3, 256, 1),
        )

        def split(feat):
            return (
                feat.unflatten(2, (2, 10, 2, 10))
                .permute(0, 2, 4, 1, 3, 5, 6)
                .reshape(-1, 3, 100, feat.size(-1))
            )

        tiles = self.attend(split(views), split(ref)).view(-1, 2, 2, 5, 5)
        common = torch.stack([full, inner], 1).view(-1, 2, 5, 5)
        code = self.encoder(x).tanh()
        batch = []
        for i in range(4):
            t = torch.rot90(tiles, i, (1, 2))
            p = torch.cat([common, t.flatten(1, 2)], 1)
            match = torch.rot90(p, i, (2, 3)).flatten(1)
            batch.append(torch.cat([match, 2 * code], 1))
        return torch.stack(batch, 1)

    def classify(self, features):
        return self.judge(features).mean(1)

    def forward(self, x):
        return self.classify(self.features(x))


def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    net = grip_fusion.build(state["model"])
    board = net.brain.board
    board.verify = PatchVerifier(board.verify)
    board.verify.judge.load_state_dict(state["judge"])
    return net.eval()
