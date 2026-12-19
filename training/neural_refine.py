"""Refine wrist tokens on a curriculum of more densely centred training examples."""

import torch
from torch.nn import functional as F

from brain_act.neural import SceneTokens
from pixel_render import PixelSim
from training.neural_readout import C
from training.pixel_eyes import cache
from training.pixel_focus import observations


@torch.inference_mode()
def measure(m, images, labels, partial=False):
    att, ix, h = [
        torch.cat(batch) for batch in zip(*(m.sparse(x) for x in images.split(8)))
    ]
    grid = (
        torch.stack(
            torch.meshgrid(torch.arange(34), torch.arange(34), indexing="xy"), -1
        ).reshape(-1, 2)
        * 4
        + 13.5
    )
    xy = att @ (grid[ix] + 4 * h[:, :, 1:3])
    rot = att @ h[:, :, 3:5]
    err = (xy - labels[:, :, :2]).norm(dim=-1) * 2
    da = (
        (torch.atan2(rot[:, :, 1], rot[:, :, 0]) - labels[:, :, 3] * 4)
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    if partial:
        row = torch.arange(len(labels))
        err, da = [x[row, row % 4] for x in (err, da)]
    print(
        int(((err < 3) & (da < 10)).sum()),
        "of",
        err.numel(),
        "median",
        float(err.median()),
        float(da.median()),
    )
    return int(((err < 3) & (da < 10)).sum())


def refine(m, x, y, pairs, target):
    val = (x[-64:].float() / 255 - 0.55) * 3
    with torch.no_grad():
        partial = torch.cat([m.fuse(b) for b in pairs.split(8)])
        partial = (partial - 0.55) * 3
    n = measure(m, val, y[-64:])
    p = measure(m, partial, target, True)
    base = n + p
    best = 0
    for it in updates(m, x[:-64], y[:-64], 900):
        print("iteration", it + 1, flush=True)
        n = measure(m, val, y[-64:])
        p = measure(m, partial, target, True)
        if n + p >= base and n + p > best:
            torch.save(m.state_dict(), C + "refined.pt")
            best = n + p
        if n >= 253 and p >= 124 and n + p >= base:
            torch.save(m.state_dict(), C + "refined.pt")
            return


def updates(m, x, y, steps):
    opt = torch.optim.AdamW(
        [*m.propose.parameters(), *m.identify.parameters()], lr=0.00068
    )
    for it in range(steps):
        j = torch.randint(len(x), (32,))
        image = (x[j].float() / 255 - 0.55) * 3
        xy, a = y[j, :, :2], y[j, :, 3]
        delta = (torch.rand(len(j), 4, 3, 2) - 0.5) * torch.tensor([5.0, 8.0, 36.0])[
            None, None, :, None
        ]
        ctr = (xy[:, :, None, :] + delta).flatten(1, 2)
        distance, idx = torch.cdist(ctr, xy).min(2)
        off = xy.gather(1, idx[:, :, None].expand(-1, -1, 2)) - ctr
        ang = a.gather(1, idx)
        v = torch.arange(28) - 13.5
        grid = torch.stack(torch.meshgrid(v, v, indexing="xy"), -1)
        rot = (torch.rand_like(ang) - 0.5) * 6.28
        rot[:, ::2] = 0
        c, s = rot.cos(), rot.sin()
        matrix = torch.stack([c, s, -s, c], -1).unflatten(-1, (2, 2))
        grid = grid.flatten(0, 1) @ matrix + ctr[:, :, None, :]
        patches = F.grid_sample(image, (grid - 79.5) / 80, align_corners=False)
        patches = patches.transpose(1, 2).reshape(-1, 3, 28, 28)
        z = m.propose(patches).reshape(len(j), 12, 5)
        reg = torch.cat(
            [
                (off.unsqueeze(-2) @ matrix.transpose(-1, -2)).squeeze(-2) / 4,
                torch.stack([((ang - rot) * 4).cos(), ((ang - rot) * 4).sin()], -1),
            ],
            -1,
        )
        pos = (distance < 4.4).float()
        loss = F.binary_cross_entropy_with_logits(
            z[:, :, 0], torch.exp(-distance.square() / 9)
        )
        loss = (
            loss
            + ((z[:, :, 1:] - reg).square() * torch.tensor([4, 4, 1, 1]))
            .sum(-1)
            .mul(pos)
            .mean()
        )
        code = (
            idx * 24
            + y[j, :, 2].long().gather(1, idx) * 4
            + torch.round((ang - rot) * 2 / torch.pi).long() % 4
        )
        logits = m.identify(F.avg_pool2d(patches, 2).flatten(1))
        loss = (
            loss
            + 0.38
            * (
                F.cross_entropy(logits, code.flatten(), reduction="none")
                * pos.flatten()
            ).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (300, 650):
            opt.param_groups[0]["lr"] *= 0.45
        if it % 100 == 99:
            yield it


if __name__ == "__main__":
    torch.manual_seed(97509)
    m = SceneTokens()
    m.load_state_dict(torch.load(C + "tokens.pt", weights_only=True))
    x, y = cache(m)
    sim = PixelSim()
    try:
        pairs, target = observations(sim)
    finally:
        sim.close()
    refine(m, x, y, pairs, target)
