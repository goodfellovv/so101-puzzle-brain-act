"""Priorities learned from occupied-cell experiments. No runtime labels."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import hard, load, mlp
from pixel_layout import layout, sample
from pixel_render import PixelSim
from training.neural_core import hot
from training.neural_destinations import SPOTS
from training.neural_priority import SITES
from training.neural_readout import C

RADIUS = 0.067


def targets(v, done, skip):
    unavailable = done | skip
    # Training labels prioritise the vulnerable cell from the paired physics assay.
    order = torch.arange(4)[None, :].expand_as(v).float()
    order = order + unavailable.float() * 10
    first = order.argmin(1)
    first[unavailable.all(1)] = 4
    risk = v - 3 * (unavailable | hot(first, 5)[:, :4].bool()).float()
    val, park = risk.max(1)
    park[val < 0.5] = 4
    return first, park


def clearance(m):
    distances = torch.cdist(SITES, torch.tensor(SPOTS, dtype=SITES.dtype))
    m.visual.weight.data[:, 1:5] = ((distances - 0.086) * 84).sigmoid()
    m.visual.weight.data[:, 5:] = ((0.023 - distances) * 320).sigmoid()
    opt = torch.optim.AdamW(m.vacancy.parameters(), lr=0.009)
    for it in range(900):
        x = torch.rand(512, 4)
        x[:300] = ((x[:300] - 0.28) * 14).sigmoid()
        z = x.min(1).values
        pred = m.vacancy(x).flatten()
        opt.zero_grad()
        F.smooth_l1_loss(pred, z, beta=0.02).backward()
        opt.step()


def train(m):
    m.select = mlp(24, 64, 5)
    m.temporary.request = mlp(12, 96, 5)
    near = (
        (RADIUS - (SITES - SITES.new_tensor([0.24, 0])).abs().amax(-1))
        .mul(156)
        .sigmoid()
    )
    m.temporary.visual.weight.data[:, 0] = near
    opt = torch.optim.AdamW(
        [*m.select.parameters(), *m.temporary.request.parameters()], lr=0.008
    )
    for i in range(1900):
        v = torch.rand(512, 4)
        v[:256] = ((v[:256] - 0.65) * 20).sigmoid()
        done = torch.rand_like(v) < 0.35
        skip = torch.rand_like(v) < 0.16
        skip[:128] = False
        done[:96] = False
        first, park = targets(v, done, skip)
        flags = torch.cat(
            [done.float() * 0.86 + torch.rand_like(v) * 0.14, skip.float()], 1
        )
        direct = m.select(torch.cat([torch.rand(512, 16), flags], 1))
        logits = m.temporary.request(torch.cat([v, flags], 1))
        penalty = F.softplus(logits[:, :4] - logits[:, 4:] + 8) * (done | skip)
        loss = (
            F.cross_entropy(direct, first)
            + F.cross_entropy(logits, park)
            + penalty.mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 1400:
            opt.param_groups[0]["lr"] *= 0.25


@torch.no_grad()
def check(m, teacher=targets):
    torch.manual_seed(478922)
    v = torch.rand(32768, 4)
    status = (torch.rand(32768, 8) < 0.4).float()
    first, park = teacher(v, status[:, :4].bool(), status[:, 4:].bool())
    direct = m.select(torch.cat([torch.rand(len(v), 16), status], 1))
    k = m.temporary.request(torch.cat([v, status], 1)).argmax(1)
    invalid = ((status[:, :4] + status[:, 4:]) * hot(k, 5)[:, :4]).sum(1) > 0
    print(
        "order errors",
        int((direct.argmax(1) != first).sum()),
        "invalid",
        int(invalid.sum()),
        "park agreement",
        float((k == park).float().mean()),
        flush=True,
    )
    if invalid.any() or (direct.argmax(1) != first).any():
        return False
    sim = PixelSim()
    y = []
    records = []
    try:
        for i in range(512):
            layout(sim, 517069, i, "яблоко")
            img = (
                torch.tensor(sim.frames(["top"])["top"]).permute(2, 0, 1).float() / 255
            )
            records.append(img)
            if len(records) == 8:
                pair = torch.stack(records)[:, None].expand(-1, 2, -1, -1, -1)
                a, ix, _, _ = m.view(pair)
                v = a @ m.temporary.visual(ix)
                occupied = a @ m.occupation(ix)
                empty = torch.zeros(8, 4)
                choice = hard(
                    m.select(torch.cat([occupied.flatten(1), empty, empty], 1))
                )
                obj, cell = m.temporary(v, empty, empty, choice)
                y.extend(torch.stack([obj.argmax(1), cell.argmax(1)], 1).tolist())
                records.clear()
    finally:
        sim.close()
    p = np.stack([sample(517069, i)[0] for i in range(512)])
    near = np.abs(p - [0.24, 0]).max(-1) < RADIUS
    near[:, 0] = False
    required = near.any(1)
    obj, cell = np.array(y).T
    park = cell >= 4
    useful = park & near[np.arange(512), obj]
    safe = (np.linalg.norm(p - SPOTS[cell - 4, None], axis=-1).min(1) > 0.065) & park
    print(
        "required",
        int(required.sum()),
        "recalled",
        int((required & useful).sum()),
        "park",
        int(park.sum()),
        "safe",
        int(safe.sum()),
        "direct errors",
        int((cell[~park] != 0).sum()),
        flush=True,
    )
    return (
        (required & useful).sum() >= 0.90 * required.sum()
        and safe.sum() >= 0.95 * park.sum()
        and not (cell[~park] != 0).any()
    )


if __name__ == "__main__":
    torch.manual_seed(195852)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "guarded.pt")
    train(net.brain)
    clearance(net.brain.temporary)
    if check(net.brain):
        torch.save(net.state_dict(), C + "ordered.pt")
