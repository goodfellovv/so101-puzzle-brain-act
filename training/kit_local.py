"""Fit shared convolutional pose features on randomly rotated fields. Labels here only."""

import argparse
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import load
from library_scene import ROOT
from training.kit_data import BASE, OUT, dataset, prepare
from training.neural_priority import SITES


def images(n):
    labels = torch.tensor(np.load(ROOT / "train-labels.npy")[:n], dtype=torch.float32)
    assert len(labels) == n
    return torch.from_numpy(np.load(ROOT / "train.npy", mmap_mode="c")[:n]), labels


def examples(x, y, b=12):
    ids = torch.randint(len(y), (b,))
    raw = x[ids].float() / 255
    t = y[ids]
    center = (t[:, :, :2] - torch.tensor([0.02, -0.16])) / 0.002
    noise = torch.rand(b, 4, 3, 2) - 0.5
    p = (
        center[:, :, None] + noise * torch.tensor([4.5, 8, 36])[None, None, :, None]
    ).flatten(1, 2)
    r, index = torch.cdist(p, center).min(2)
    offset = center.gather(1, index[:, :, None].expand(-1, -1, 2)) - p
    angle = t[:, :, 3].gather(1, index)
    theta = (torch.rand_like(r) - 0.5) * 6.2831853
    theta[:, ::2] = 0
    rot = torch.stack(
        [theta.cos(), theta.sin(), -theta.sin(), theta.cos()], -1
    ).unflatten(-1, (2, 2))
    axis = torch.arange(28) - 13.5
    window = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).flatten(0, 1)
    grid = window @ rot + p[:, :, None, :]
    z = F.grid_sample(raw, (grid - 79.5) / 80, align_corners=False)
    chips = z.transpose(1, 2).reshape(-1, 3, 28, 28)
    target = torch.cat(
        [
            (offset[:, :, None] @ rot.transpose(-1, -2)).squeeze(2) / 4,
            torch.stack([((angle - theta) * 4).cos(), ((angle - theta) * 4).sin()], -1),
        ],
        -1,
    )
    return (chips - 0.55) * 3, r.flatten(), target.flatten(0, 1)


@torch.no_grad()
def measure(m, x, y):
    preds = torch.cat([m((z.float() / 255 - 0.55) * 3) for z in x.split(12)])
    values = preds.flatten(2).transpose(1, 2)
    scores, ix = values[:, :, 0].topk(48, dim=-1)
    h = values.gather(1, ix[:, :, None].expand(-1, -1, 5))
    xy = SITES[ix] + h[:, :, 1:3] * 0.008
    dist = (
        torch.cdist(y[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist") * 1000
    )
    angle = (
        (torch.atan2(h[:, :, 4], h[:, :, 3])[:, None] - y[:, :, 3:4] * 4)
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    near = dist.amin(2)
    correct = ((dist < 3) & (angle < 10)).any(2)
    select = (scores[:, None] - dist.gt(8) * 1e3).argmax(2, keepdim=True)
    top = (dist.gather(2, select) < 3) & (angle.gather(2, select) < 10)
    report = []
    for k in range(2):
        subset = y[:, :, 4].long() // 4 == k
        report.append(
            [
                round(float(q[subset].float().mean()), 4)
                for q in (near <= 4, correct, top[:, :, 0])
            ]
        )
    print("available/pose/top1", report, flush=True)
    return (
        min(a[0] for a in report),
        min(a[1] for a in report),
        min(a[2] for a in report),
    )


def train(camera, n):
    prepare()
    torch.manual_seed(51297 + camera)
    net = load(BASE)
    m = [net.brain.view, net.act.attention][camera].propose
    raw, y = images(n)
    val, t = dataset("dev")
    opt = torch.optim.AdamW(m.parameters(), lr=0.0007)
    best, last = -1, 0
    for it in range(1, 1051):
        inputs, r, want = examples(raw[:, camera], y)
        pred = m(inputs).flatten(1)
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], (-r.square() / 9).exp())
        loss = (
            loss
            + ((pred[:, 1:] - want).square() * torch.tensor([4, 4, 1, 1]))
            .sum(1)
            .mul(r < 4.2)
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (300, 650):
            opt.param_groups[0]["lr"] *= 0.45
        if it % 100 == 0 or it == 1050:
            print("camera", camera, "update", it, end=" ")
            a, b, c = measure(m, val[:64, camera], t[:64])
            score = 2 * a + 2 * b + c
            if score > best:
                last = it
                best = score
                saved = deepcopy(m.state_dict())
                torch.save(saved, OUT / f"propose-{camera}.pt")
            if (a >= 0.97 and b >= 0.90 and c >= 0.90) or it - last >= 300:
                break
    m.load_state_dict(saved)
    print("all", camera, end=" ")
    measure(m, val[:, camera], t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=256)
    args = p.parse_args()
    for c in [1, 0]:
        train(c, args.count)
