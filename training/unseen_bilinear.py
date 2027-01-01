"""U39. Reduce texture dependence by fitting just a bilinear wrist prediction head."""

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_focus import better, groups, score
from training.unseen_grip_data import MODELS


class Alignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(576, 20)
        self.linear = nn.Linear(28, 2)
        self.pair = nn.Bilinear(28, 8, 2, bias=False)

    def inputs(self, z, query, initial):
        location = (query[:, :2] - 79.5) / 40
        context = torch.cat([location, query[:, 2:], initial], 1)
        features = torch.cat([self.project(z), context], 1)
        return features, context

    def forward(self, z, query, initial):
        features, context = self.inputs(z, query, initial)
        delta = self.linear(features) + self.pair(features, context)
        return initial + F.pad(delta, (0, 2))


def examples(batch):
    z, q, initial, target = batch
    ok = (target[:, :2] - initial[:, :2]).norm(dim=1) < 1.65
    return tuple(v[ok] for v in (z, q, initial, target))


def reduce(net, x):
    avg = x.mean(0)
    centered = x - avg
    d, v = torch.linalg.eigh(centered.T @ centered / len(x))
    direction = (v[:, -20:] / d[-20:].sqrt()[None]).T * 0.30
    net.project.weight.copy_(direction)
    net.project.bias.copy_(-direction @ avg)


def regression(net, group):
    a, b = net.inputs(*group[:3])
    design = torch.cat(
        [F.pad(a, (0, 1), value=1), (a[:, :, None] * b[:, None]).flatten(1)], 1
    )
    target = group[-1][:, :2] - group[2][:, :2]
    return design.T @ design / len(a), design.T @ target / len(a)


@torch.no_grad()
def fit():
    prepare()
    dest = MODELS / "u39.pt"
    if dest.exists():
        raise FileExistsError(dest)
    syn = groups("synthetic-train")
    split = 13 * 48 * 4
    synth = examples(tuple(t[:split] for t in syn))
    control = tuple(t[split:] for t in syn)
    dev = groups("dev", "trio-dev")
    old = examples(groups("train", "trio-train"))
    a, b = score(None, dev, "base"), score(None, control, "new")
    net = Alignment()
    reduce(net, torch.cat([old[0], synth[0]]))
    p, q = regression(net, old)
    r, s = regression(net, synth)
    cov = 0.38 * p + 0.62 * r
    rhs = 0.38 * q + 0.62 * s
    best = None
    for reg in torch.logspace(0, -3.5, 8):
        beta = torch.linalg.solve(cov + reg * torch.eye(len(cov)), rhs).T
        net.linear.weight.copy_(beta[:, :28])
        net.linear.bias.copy_(beta[:, 28])
        net.pair.weight.copy_(beta[:, 29:].reshape(2, 28, 8))
        cur, proc = score(net, dev, round(float(reg), 6)), score(net, control, "new")
        valid = better(a, cur) and proc[0] < b[0] and proc[1] <= b[1]
        key = (not valid, 2 * proc[0] + cur[0], proc[2] + cur[2])
        if best is None or key < best:
            best, chosen = key, float(reg)
            torch.save(net.state_dict(), dest)
        if valid and cur[0] <= 0.65 * a[0] and proc[0] <= 0.65 * b[0]:
            break
    net.load_state_dict(torch.load(dest, weights_only=True))
    passed = not best[0]
    print("chosen", chosen, best, checksum(dest), flush=True)
    score(net, dev, "dev")
    score(net, control, "held K53")
    for name in ("procedural", "neighbors"):
        held = groups(name)
        original = score(None, held, name)
        update = score(net, held, name)
        passed &= (
            better(original, update)
            if name == "neighbors"
            else update[0] <= original[0] and update[1] <= original[1]
        )
    print("passed", passed, flush=True)


if __name__ == "__main__":
    fit()
