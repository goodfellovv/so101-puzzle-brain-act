"""Fit the image memory from the development collections and measure inventory errors."""

import torch
from torch.nn import functional as F

from brain_act.catalogue import CatalogueView
from brain_act.floating import load
from training.kit_data import BASE, OUT, dataset, prepare
from training.kit_local import images
from training.neural_priority import SITES


def offsets(a):
    mat = torch.stack([a.cos(), a.sin(), -a.sin(), a.cos()], -1).unflatten(-1, (2, 2))
    t = torch.linspace(-8.5, 8.5, 9)
    grid = torch.stack(torch.meshgrid(t, t, indexing="xy"), -1).flatten(0, 1)
    return grid @ mat


@torch.no_grad()
def visual(base, camera, n=512):
    m = CatalogueView()
    pre = [base.brain.view, base.act.attention][camera]
    m.grid.copy_(pre.grid)
    m.mix.copy_(pre.mix)
    m.positions.copy_((SITES - torch.tensor([0.02, -0.16])) / 0.002)
    m.propose.load_state_dict(
        torch.load(OUT / f"propose-{camera}.pt", weights_only=True)
    )
    bank = m.appearance
    angles = (
        torch.arange(4)[:, None] * torch.pi / 2
        + torch.arange(-2, 3)[None] * torch.pi / 10
    )
    bank.windows.copy_(offsets(angles))
    raw, y = images(n)
    sums = torch.zeros(48, 243)
    for x, t in zip(raw[:, camera].split(16), y.split(16), strict=True):
        centers = (t[:, :, :2] - torch.tensor([0.02, -0.16])) / 0.002
        grid = (centers[:, :, None] + offsets(t[:, :, 3]) - 79.5) / 80
        patch = F.grid_sample((x.float() / 255 - 0.55) * 3, grid, align_corners=False)
        labels = (t[:, :, 4].long() * 6 + t[:, :, 2].long()).flatten()
        features = bank.encode(patch.transpose(1, 2).flatten(2)).flatten(0, 1)
        sums.index_add_(0, labels, features)
    bank.keys.copy_(F.normalize(sums, dim=-1))
    return m


@torch.inference_mode()
def measure(m, camera, data):
    x, y = data
    rows = []
    for z in x[:, camera].split(8):
        attention, ix, h, ident, p = m.retrieve((z.float() / 255 - 0.55) * 3)
        xy = SITES[ix] + h[:, :, 1:3] * 0.008
        rows.append(
            (xy[:, :4], p, attention @ xy, attention @ h[:, :, 3:5], ident[:, :4])
        )
    peaks, p, pred, rot, ident = (torch.cat(v) for v in zip(*rows, strict=True))
    true = y[:, :, 4].long()
    dist = torch.cdist(peaks, y[:, :, :2], compute_mode="donot_use_mm_for_euclid_dist")
    nearest = dist.argmin(2)
    err = (pred.gather(1, true[:, :, None].expand(-1, -1, 2)) - y[:, :, :2]).norm(
        dim=-1
    ) * 1000
    angle = (
        (torch.atan2(rot[:, :, 1], rot[:, :, 0]).gather(1, true) - y[:, :, 3] * 4)
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    cls = p.argmax(-1)
    acc = (cls == true.gather(1, nearest)) & (dist.amin(2) < 0.01)
    exact = (cls.sort(1).values == true.sort(1).values).all(1)
    face = ident.flatten(-2).argmax(-1) // 4 == (
        (true * 6 + y[:, :, 2].long()).gather(1, nearest)
    )
    print(
        "camera",
        camera,
        "id",
        int(acc.sum()),
        "face+id",
        int(face.sum()),
        "inventory",
        int(exact.sum()),
        "of",
        len(x),
        flush=True,
    )
    for k in (0, 1):
        msk = true // 4 == k
        good = (err < 3) & (angle < 10) & msk
        print(
            "kit",
            k,
            "pose",
            int(good.sum()),
            "of",
            int(msk.sum()),
            "median error mm/deg",
            round(float(err[msk].median()), 3),
            round(float(angle[msk].median()), 3),
            flush=True,
        )
    return float(acc.float().mean()), float(exact.float().mean())


def main():
    prepare()
    net = load(BASE)
    dev = dataset("dev")
    for cam in [1, 0]:
        m = visual(net, cam)
        metric = measure(m, cam, dev)
        torch.save(m.state_dict(), OUT / f"view-{cam}.pt")
        print("criteria", metric, metric[0] >= 0.95 and metric[1] >= 0.85, flush=True)


if __name__ == "__main__":
    main()
