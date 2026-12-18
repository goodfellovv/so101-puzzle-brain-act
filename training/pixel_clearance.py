"""Offline sequencing for the priority head, including clearance for later grasps."""

import itertools
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import load, tensor
from pixel_layout import layout, sample
from pixel_render import PixelSim
from task import COMMANDS

CELLS = torch.tensor(
    [[0.2195, 0.0205], [0.2605, 0.0205], [0.2195, -0.0205], [0.2605, -0.0205]]
)


def clearance(p):
    return (p.unsqueeze(-2) - CELLS).abs().amax(-1)


def train(model):
    torch.manual_seed(27175)
    opt = torch.optim.AdamW(model.encode.parameters(), lr=0.004)
    for it in range(600):
        p = torch.rand(512, 2) * 0.24 + torch.tensor([0.1, -0.12])
        xy = p / 0.002 + torch.tensor([-10, 80])
        z = model.encode((xy - 80) / 32)
        d = clearance(p)
        loss = F.binary_cross_entropy_with_logits(z, (0.052 - d).mul(265).sigmoid())
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt = torch.optim.AdamW(model.select.parameters(), lr=0.006)
    # Exhaustive short horizon used only for the teacher's synthetic labels.
    perm = torch.tensor(list(itertools.permutations(range(4))))
    ranks = perm.argsort(1)
    later = (ranks[:, :, None] > ranks[:, None, :]).float()
    # Protect the nominal 0,1,2,3 assembly sequence where clearance allows it.
    prefer = torch.triu(torch.ones(4, 4), diagonal=1)
    for it in range(1750):
        p = torch.rand(384, 4, 2) * 0.24 + torch.tensor([0.1, -0.12])
        xy = p / 0.002 + torch.tensor([-10, 80])
        done = torch.rand(384, 4) < 0.37
        skip = torch.rand(384, 4) < 0.04
        complete = done | skip
        free = ~complete
        valid = free[:, None, :] & free[:, :, None]
        d = clearance(p)
        margin = (0.053 - d).mul(285).sigmoid()
        cost = (margin * 9 + 0.22 * prefer) * valid
        total = cost.flatten(1) @ later.flatten(1).T
        total += (complete.float()[:, perm[:, 0]]) * 50
        first = perm[total.argmin(1), 0]
        first[complete.all(1)] = 4
        status = torch.cat([done, skip], 1).float()
        status = status * 0.78 + torch.rand_like(status) * 0.22
        enc = model.encode((xy - 80) / 32).sigmoid().detach().flatten(1)
        pred = model.select(torch.cat([enc, status], 1))
        loss = F.cross_entropy(pred, first)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == 1400:
            opt.param_groups[0]["lr"] = 0.0015


@torch.inference_mode()
def count(p, xy, model, steps=4):
    done = torch.zeros(len(p), 4)
    bad = torch.zeros(3)
    for _ in range(steps):
        sel = model.scores(xy, torch.cat([done, torch.zeros_like(done)], 1)).argmax(1)
        if (sel == 4).any() or (done[torch.arange(len(p)), sel] != 0).any():
            raise ValueError("selected a finished piece")
        done[torch.arange(len(p)), sel] = 1
        d = clearance(p)[torch.arange(len(p)), :, sel]
        near = d.masked_fill(done.bool(), 1).amin(1)
        bad += (near[:, None] < torch.tensor([0.045, 0.054, 0.062])).sum(0)
        xy[torch.arange(len(p)), sel] = CELLS[sel] / 0.002 + torch.tensor([-10, 80])
    return bad.int().tolist()


@torch.inference_mode()
def check(old, new):
    p = torch.tensor(np.stack([sample(193640, i)[0] for i in range(256)])).float()
    xy = p / 0.002 + torch.tensor([-10, 80])
    full = [count(p, xy.clone(), model) for model in [old.order, new]]
    print("ideal sequence risk 45/54/62", full, flush=True)
    s = PixelSim()
    try:
        positions = []
        views = []
        for i in range(96):
            seed = 525478
            fruit = list(COMMANDS)[i % 6]
            layout(s, seed, i, fruit)
            frame = tensor(s.frames(["top"])["top"])
            views.append(old.attention(frame[:, None].expand(-1, 2, -1, -1, -1))[0])
            positions.append(sample(seed, i)[0])
    finally:
        s.close()
    p = torch.tensor(np.stack(positions)).float()
    xy = torch.cat(views)
    first = [count(p, xy.clone(), model, steps=1) for model in [old.order, new]]
    print("observed first risk 45/54/62", first, flush=True)
    if full[1][1] <= 0.8 * full[0][1] and first[1][0] <= first[0][0]:
        torch.save(new.state_dict(), "checkpoints/pixel-clearance.pt")


if __name__ == "__main__":
    old = load("checkpoints/pixel-v7.pt").brain
    new = deepcopy(old.order)
    train(new)
    check(old, new)
