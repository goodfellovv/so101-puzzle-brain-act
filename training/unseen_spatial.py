"""Learn a shared representation of the nine spatial tokens of a wrist glimpse."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.pointing import Multiple, Spatial
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_coherence_fit import DEV, TRAIN, holdouts, load
from training.unseen_focus import error, groups
from training.unseen_grip_data import MODELS
from training.unseen_texture import read


class LocalMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Sequential(
            nn.LayerNorm(576),
            nn.Unflatten(1, (64, 3, 3)),
            nn.Conv2d(64, 12, 1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.mix = nn.Sequential(
            nn.Linear(120, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, z, query, initial, prior):
        look = F.dropout(self.appearance(z), 0.08, self.training)
        where = torch.cat([(query[:, :2] - 79.5) / 40, query[:, 2:]], -1)
        features = torch.cat([look, where, initial, prior], 1)
        return prior + F.pad(self.mix(features), (0, 2))


def parent():
    out = Multiple([Spatial() for _ in range(4)])
    out.load_state_dict(read(MODELS / "u42.pt"))
    return out.requires_grad_(False).eval()


@torch.no_grad()
def cache(net, data):
    z, q, a, t = data
    p = net(z, q, a)
    return z, q, a, p, t


@torch.no_grad()
def score(net, group):
    x = error(net(*group[:-1]), group[-1])
    pos = x[:, :2].norm(dim=1) * 4
    return (
        int(((pos >= 3) | (x[:, 2].abs() >= 10)).sum()),
        int((pos > 10).sum()),
        round(float(pos.quantile(0.95)), 4),
    )


def sample(group, n):
    *_, prior, target = group
    coarse = target[:, :2].norm(dim=1)
    difficulty = (prior[:, :2] - target[:, :2]).norm(dim=1)
    weight = (coarse <= 2) * (1 + 1.6 * (difficulty > 0.52))
    idx = torch.multinomial(weight, n, replacement=True)
    return [t[idx] for t in group]


def fit():
    prepare()
    torch.manual_seed(818520)
    path = MODELS / "u129.pt"
    if path.exists():
        raise FileExistsError(path)
    base = parent()
    train = load(TRAIN)
    dev = load(DEV)
    valid = [
        cache(base, item)
        for item in [*holdouts(), dev[:-1], tuple(t[dev[-1]] for t in dev[:-1])]
    ]
    source = [
        cache(base, item)
        for item in [
            groups("train", "trio-train"),
            tuple(t[: 13 * 48 * 4] for t in groups("synthetic-train")),
            train[:-1],
            tuple(t[train[-1]] for t in train[:-1]),
        ]
    ]
    net = LocalMap().eval()
    baseline = [score(net, item) for item in valid]
    assert [a[:2] for a in baseline] == [
        (22, 3),
        (27, 10),
        (60, 13),
        (19, 3),
        (73, 9),
        (37, 3),
    ]
    print("base", baseline, flush=True)
    limits = [25, 28, 60, 21, 60, 28]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best, last = None, 0
    for i in range(1, 601):
        net.train()
        batch = [
            sample(item, n) for item, n in zip(source, (56, 48, 48, 24), strict=True)
        ]
        z, q, a, b, target = [torch.cat(items) for items in zip(*batch, strict=True)]
        pred = net(z, q, a, b)
        loss = F.smooth_l1_loss(
            pred[:, :2], target[:, :2], beta=0.44, reduction="none"
        ).mean(1)
        reliable = (b[:, :2] - target[:, :2]).norm(dim=1) < 0.42
        loss = (
            loss.mean()
            + 0.58 * ((pred[:, :2] - b[:, :2]).square().sum(1) * reliable).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if i in (175, 375):
            opt.param_groups[0]["lr"] *= 0.5
        if i % 25:
            continue
        net.eval()
        results = [score(net, item) for item in valid]
        excess = [
            max(0, m - cap) + 5 * max(0, g - first[1])
            for (m, g, _), cap, first in zip(results, limits, baseline, strict=True)
        ]
        key = sum(excess), sum(x[0] for x in results[-2:]), sum(x[0] for x in results)
        if best is None or key < best:
            best, last = key, i
            torch.save(net.state_dict(), path)
        print(i, results, "best", last, flush=True)
        if key[0] == 0 or i - last >= 175:
            break
    print("chosen", last, best, checksum(path), "passed", best[0] == 0, flush=True)


if __name__ == "__main__":
    fit()
