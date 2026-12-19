"""Only training and held-out diagnostics have access to position / angle labels."""

import torch
from torch.nn import functional as F

from brain_act.neural import SceneTokens
from training.pixel_eyes import cache


def train(m, x, y):
    opt = torch.optim.AdamW(
        [*m.propose.parameters(), *m.identify.parameters()], lr=0.003
    )
    best = 0
    for it in range(900):
        j = torch.randint(len(x) - 64, (32,))
        image = (x[j].float() / 255 - 0.55) * 3
        xy, a = y[j, :, :2], y[j, :, 3]
        delta = (torch.rand(len(j), 4, 2, 2) - 0.5) * torch.tensor([7.0, 38.0])[
            None, None, :, None
        ]
        ctr = (xy[:, :, None, :] + delta).flatten(1, 2)
        distance, idx = torch.cdist(ctr, xy).min(2)
        off = xy.gather(1, idx[:, :, None].expand(-1, -1, 2)) - ctr
        ang = a.gather(1, idx)
        v = torch.arange(28) - 13.5
        grid = torch.stack(torch.meshgrid(v, v, indexing="xy"), -1)
        rot = (torch.rand_like(ang) - 0.5) * 6.28
        c, s = rot.cos(), rot.sin()
        matrix = torch.stack([c, s, -s, c], -1).unflatten(-1, (2, 2))
        grid = grid.flatten(0, 1) @ matrix + ctr[:, :, None, :]
        patches = F.grid_sample(image, (grid - 79.5) / 80, align_corners=False)
        patches = patches.transpose(1, 2).reshape(-1, 3, 28, 28)
        z = m.propose(patches).reshape(len(j), 8, 5)
        target = torch.cat(
            [
                (off.unsqueeze(-2) @ matrix.transpose(-1, -2)).squeeze(-2) / 4,
                torch.stack([((ang - rot) * 4).cos(), ((ang - rot) * 4).sin()], -1),
            ],
            -1,
        )
        pos = (distance < 4.4).float()
        loss = F.binary_cross_entropy_with_logits(
            z[:, :, 0], torch.exp(-distance.square() / 10)
        )
        loss = (
            loss
            + ((z[:, :, 1:] - target).square() * torch.tensor([3, 3, 1, 1]))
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
            + 0.25
            * (
                F.cross_entropy(logits, code.flatten(), reduction="none")
                * pos.flatten()
            ).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (450, 700):
            opt.param_groups[0]["lr"] *= 0.35
        if it % 100 == 99:
            score = validate(m, x[-64:], y[-64:], it + 1)
            if score > best:
                torch.save(m.state_dict(), "checkpoints/neural/tokens.pt")
                best = score
            if score >= 250:
                break


@torch.inference_mode()
def validate(m, x, y, it):
    out = [m.sparse((z.float() / 255 - 0.55) * 3) for z in x.split(8)]
    att, ix, v = [torch.cat(s) for s in zip(*out)]
    anchor = (
        torch.stack(
            torch.meshgrid(torch.arange(34), torch.arange(34), indexing="xy"), -1
        ).reshape(-1, 2)
        * 4
        + 13.5
    )
    xy = att @ (anchor[ix] + 4 * v[:, :, 1:3])
    rot = att @ v[:, :, 3:5]
    err = (xy - y[:, :, :2]).norm(dim=-1) * 2
    da = (
        (torch.atan2(rot[:, :, 1], rot[:, :, 0]) - y[:, :, 3] * 4)
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    good = int(((err < 3) & (da < 10)).sum())
    print(
        it,
        good,
        "of 256",
        int((err < 3).sum()),
        int((da < 10).sum()),
        "median",
        float(err.median()),
        float(da.median()),
        flush=True,
    )
    return good


if __name__ == "__main__":
    torch.manual_seed(923552)
    m = SceneTokens()
    train(m, *cache(m))
