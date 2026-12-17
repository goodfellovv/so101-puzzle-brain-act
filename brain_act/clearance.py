"""Neural choice of a temporary placement and an additional ACT output head."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def priorities():
    return nn.Sequential(nn.Linear(18, 64), nn.GELU(), nn.Linear(64, 2))


def context(identity, scope, first):
    return torch.cat(
        [F.one_hot(identity, 4), F.one_hot(scope, 9), F.one_hot(first, 5)], 1
    ).float()


class Clearance(nn.Module):
    def __init__(self):
        super().__init__()
        # One obstruction score and four scores for alternative drop areas.
        self.scene = nn.Sequential(
            nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 5)
        )
        self.priority = None
        self.drop = nn.Bilinear(320, 8, 96, bias=False).double()

    def select(self, points, tokens=None):
        x = torch.as_tensor(points, dtype=torch.float32)
        values = self.scene((x - x.new_tensor([0.20, 0])) * 10)
        if tokens is not None and self.priority is not None:
            # Compete direct assembly and temporary movement across all pieces.
            adjust = self.priority(tokens)
            scores = torch.stack([values[:, 0] + adjust[:, 0], adjust[:, 1]], 1)
            src, option = divmod(int(scores.flatten().argmax()), 2)
            if option:
                return src, None
            return src, int(values[:, 1:].amin(dim=0).argmax())
        src = int(torch.cat([values.new_zeros(1), values[:, 0]]).argmax()) - 1
        if src < 0:
            return None
        # A slot is only as good as the lowest score among its visible neighbors.
        dst = int(values[:, 1:].amin(dim=0).argmax())
        return src, dst

    def predict(self, pick, region, x, destination):
        # Both halves are decoded together from the same observation and ACT
        # queries. The second head is conditioned on a learned destination.
        goal = torch.tensor([[region]])
        z = pick.decode(goal)
        v = torch.as_tensor(x, dtype=torch.float64)[None]
        grasp = torch.einsum(
            "bti,oij,bj->bto", z, pick.control.weight, pick.sense(v)
        ).reshape(-1, 6)[: pick.length]
        dest = F.one_hot(torch.tensor([destination]), 4).double()
        context = torch.cat([v.new_ones((1, 1)), v[:, :3], dest], 1)
        release = torch.einsum("bti,oij,bj->bto", z, self.drop.weight, context).reshape(
            -1, 6
        )
        return torch.cat([grasp, release], 0).numpy()

    def request(self, poses, scale, reach, objects, intent):
        xy = (np.stack([p for p, _ in poses]) - reach.camera.numpy()) / scale
        tokens = context(
            objects // 24,
            intent[1].expand(len(objects)),
            intent[2].expand(len(objects)),
        )
        return self.select(xy, tokens)
