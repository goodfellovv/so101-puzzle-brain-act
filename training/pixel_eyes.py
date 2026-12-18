import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import Attention
from training.pixel_data import ROOT


@torch.no_grad()
def cache(m):
    raw = np.load(ROOT / "wrist.npy", mmap_mode="c")
    y = torch.tensor(np.load(ROOT / "labels.npy"), dtype=torch.float)
    # Supervised initialization of the spatial transformer and visibility prior.
    m.grid.copy_(torch.tensor(np.load(ROOT / "lattice.npz")["grid"]))
    rgb = torch.from_numpy(raw[:64]).permute(0, 1, 4, 2, 3).float() / 255
    z = F.grid_sample(
        rgb.flatten(0, 1), m.grid.repeat(64, 1, 1, 1), align_corners=False
    )
    mu = z.reshape(64, 2, 3, 160, 160).mean((0, 2))
    m.mix.copy_((F.avg_pool2d((mu > 0.22).float(), 19, 1, 9) * 12).reshape_as(m.mix))
    imgs = torch.empty(len(y), 3, 160, 160, dtype=torch.uint8)
    for i in range(0, len(y), 16):
        batch = (
            torch.from_numpy(raw[i : min(len(y), i + 16)])
            .permute(0, 1, 4, 2, 3)
            .float()
        )
        imgs[i : i + 16] = m.fuse(batch).round().byte()
    return imgs, y


def train(m, x, y, steps=1800):
    learn = list(m.propose.parameters()) + list(m.identify.parameters())
    opt = torch.optim.AdamW(learn, lr=0.003)
    rng = torch.Generator().manual_seed(43620)
    n = len(x) - 64
    best = 0
    for it in range(steps):
        ids = torch.randint(n, (32,), generator=rng)
        im = (x[ids].float() / 255 - 0.55) * 3
        xy, face, a = y[ids, :, :2], y[ids, :, 2].long(), y[ids, :, 3]
        obj = torch.arange(4)[None, :].expand(len(ids), 4)
        # Supervised off-centre patches and hard negatives.
        d = (torch.rand(len(ids), 4, 2, 2) - 0.5) * torch.tensor([7.0, 38.0])[
            None, None, :, None
        ]
        ctr = (xy[:, :, None, :] + d).flatten(1, 2)
        gt = torch.cdist(ctr, xy)
        dist, idx = gt.min(2)
        delta = xy.gather(1, idx[:, :, None].expand(-1, -1, 2)) - ctr
        ang = a.gather(1, idx)
        v = torch.arange(28) - 13.5
        grid = torch.stack(torch.meshgrid(v, v, indexing="xy"), -1)
        rot = (torch.rand_like(ang) - 0.5) * 6.28
        c, s = rot.cos(), rot.sin()
        matrix = torch.stack([c, s, -s, c], -1).unflatten(-1, (2, 2))
        grid = grid.flatten(0, 1) @ matrix + ctr[:, :, None, :]
        patches = F.grid_sample(im, (grid - 79.5) / 80, align_corners=False)
        patches = patches.transpose(1, 2).reshape(-1, 3, 28, 28)
        z = m.propose(patches).reshape(len(ids), 8, 5)
        target = torch.cat(
            [
                (delta.unsqueeze(-2) @ matrix.transpose(-1, -2)).squeeze(-2) / 4,
                torch.stack([((ang - rot) * 4).cos(), ((ang - rot) * 4).sin()], -1),
            ],
            -1,
        )
        pos = (dist < 4.4).float()
        loss = F.binary_cross_entropy_with_logits(
            z[:, :, 0], torch.exp(-dist.square() / 10)
        )
        loss = (
            loss
            + ((z[:, :, 1:] - target).square() * torch.tensor([3, 3, 1, 1]))
            .sum(-1)
            .mul(pos)
            .mean()
        )
        turn = torch.randint(4, a.shape)
        crops = m.patches(
            im,
            xy + torch.randn_like(xy) * 0.38,
            a - turn * torch.pi / 2 + torch.randn_like(a) * 0.075,
        )
        code = obj * 24 + face * 4 + turn
        logits = m.identify(crops.flatten(0, 1))
        loss = loss + 0.25 * F.cross_entropy(logits, code.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (1000, 1500):
            opt.param_groups[0]["lr"] *= 0.35
        if it % 200 == 199 or it == steps - 1:
            val = validate(m, x[-64:], y[-64:], it + 1)
            if val > best:
                torch.save(m.state_dict(), "checkpoints/pixel-eyes.pt")
                best = val
            if val >= 231:
                break


@torch.no_grad()
def validate(m, x, y, it):
    pairs = np.load(ROOT / "wrist.npy", mmap_mode="c")[
        len(np.load(ROOT / "labels.npy")) - 64 : len(np.load(ROOT / "labels.npy"))
    ]
    preds = []
    for i in range(0, 64, 8):
        preds.append(
            m(torch.from_numpy(pairs[i : i + 8]).permute(0, 1, 4, 2, 3).float() / 255)
        )
    xy, a, _score = [torch.cat(s) for s in zip(*preds)]
    err = (xy - y[:, :, :2]).norm(dim=-1) * 2
    da = (
        (torch.atan2(a[:, :, 1], a[:, :, 0]) - y[:, :, 3] * 4).cos().clamp(-1, 1).acos()
        * 45
        / torch.pi
    )
    ok = ((err < 3) & (da < 10)).sum().item()
    print(
        it,
        "<=3mm",
        int((err < 3).sum()),
        "<=10deg",
        int((da < 10).sum()),
        "both",
        ok,
        "median mm,deg",
        err.median().item(),
        da.median().item(),
        flush=True,
    )
    return ok


if __name__ == "__main__":
    torch.manual_seed(75015)
    m = Attention()
    x, y = cache(m)
    print(x.shape)
    train(m, x, y)
