"""Transfer calibrated keys, then measure pickup and availability on all three sets."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.catalogue import Inventory, PictureAttention
from brain_act.kit import load
from brain_act.neural import mlp
from training.kit_data import OUT, dataset, prepare
from training.kit_identity import offsets
from training.neural_priority import SITES


def read(key):
    return torch.load(OUT / f"{key}.pt", weights_only=True)


@torch.no_grad()
def keys(bank, source, labels):
    sums = torch.zeros(24, 243)
    for x, t in zip(source.split(16), labels.split(16), strict=True):
        idx = (t[:, :, 4].long() - 8) * 6 + t[:, :, 2].long()
        centers = (t[:, :, :2] - torch.tensor([0.02, -0.16])) / 0.002
        grid = (centers[:, :, None] + offsets(t[:, :, 3]) - 79.5) / 80
        patch = F.grid_sample((x.float() / 255 - 0.55) * 3, grid, align_corners=False)
        features = PictureAttention.encode(patch.transpose(1, 2).flatten(2))
        sums.index_add_(0, idx[idx >= 0], features[idx >= 0])
    if not (sums.norm(dim=1) > 0).all():
        raise ValueError("Incomplete face coverage in training")
    return torch.cat([bank.keys, F.normalize(sums, dim=-1)])


@torch.no_grad()
def create(base):
    net = load(OUT / (base + ".pt"))
    x, y = dataset("trio-train")
    b = net.brain
    for camera, view in enumerate((b.view, net.act.attention)):
        v = view.appearance
        v.keys = nn.Parameter(keys(v, x[:, camera], y))
    b.instruction = mlp(96, 96, 18)
    b.goal = mlp(22, 80, 14)
    cmd, goal = read("dogs-text")
    b.instruction.load_state_dict(cmd)
    b.goal.load_state_dict(goal)
    p, v = read("dogs-board")
    b.board.prototype = nn.Parameter(p)
    b.board.verify.load_state_dict(v)
    net.act.contact.load_state_dict(read("dogs-contact"))
    torch.save(net.state_dict(), OUT / "k36.pt")
    print("assembled", base, "-> k36", flush=True)


def truth(t):
    return F.one_hot(t[:, :, 4].long(), 12).amax(1).reshape(-1, 3, 4).float()


@torch.no_grad()
def evidence(brain, images, labels):
    rows = []
    for z in images.split(8):
        _, _, h, v, _ = brain.view.retrieve((z.float() / 255 - 0.55) * 3)
        rows.append(Inventory.signals(h, v))
    return torch.cat(rows), truth(labels)


@torch.no_grad()
def availability(head, cache):
    s, y = cache
    scores, number = head.decode(s)
    exact = ((scores > 0) == y.bool()).all(-1) & (number.argmax(-1) == y.sum(-1))
    full = y.sum(-1) == 4
    stats = [int(exact[:, j].sum()) for j in range(3)]
    return stats, [int(exact[full].sum()), int(full.sum())]


@torch.no_grad()
def pose(view, images, y):
    results = []
    for z, t in zip(images.split(8), y.split(8), strict=True):
        a, ix, h, _, _ = view.retrieve((z.float() / 255 - 0.55) * 3)
        response = torch.cat([SITES[ix] + h[:, :, 1:3] * 0.008, h[:, :, 3:]], -1)
        ids = t[:, :, 4].long()
        values = (a @ response).gather(1, ids[:, :, None].expand(-1, -1, 4))
        dist = (values[:, :, :2] - t[:, :, :2]).norm(dim=-1) * 1000
        angle = (
            (torch.atan2(values[:, :, 3], values[:, :, 2]) - 4 * t[:, :, 3])
            .cos()
            .clamp(-1, 1)
            .acos()
            * 45
            / torch.pi
        )
        results.append(torch.stack([dist, angle], -1))
    d, r = torch.cat(results).unbind(-1)
    group = y[:, :, 4].long() // 4
    miss = (d >= 3) | (r >= 10)
    return [
        [
            int((miss & (group == j)).sum()),
            int(((d > 10) & (group == j)).sum()),
            int((group == j).sum()),
        ]
        for j in range(3)
    ]


def report(key):
    net = load(OUT / (key + ".pt"))
    for split in ["trio-dev", "dev"]:
        x, y = dataset(split)
        stats, full = availability(net.brain.inventory, evidence(net.brain, x[:, 0], y))
        print(
            key,
            split,
            "correct by target",
            stats,
            "full",
            full,
            "of",
            len(y),
            flush=True,
        )
        print(
            key,
            split,
            "wrist [miss, >10 mm, n]",
            pose(net.act.attention, x[:, 1], y),
            flush=True,
        )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--base")
    p.add_argument("--report", default="k36")
    args = p.parse_args()
    if args.base:
        create(args.base)
    report(args.report)
