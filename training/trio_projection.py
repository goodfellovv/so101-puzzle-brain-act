"""Fit print-to-feature linear layers on two collections and freeze before transfer."""

from argparse import ArgumentParser

import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, dataset, prepare
from training.kit_identity import offsets
from training.trio_reference import prints, similarity
from training.trio_transfer import availability, evidence, pose


def rows(x):
    z = x.flatten(2)
    return torch.cat([z, z.mean(-1, True), torch.ones_like(z[:, :, :1])], -1)


def projection(sources, targets):
    """Fit only shared neighbourhoods. Every output uses one colour channel."""
    x = rows(sources)
    match = similarity(targets, x[:, :, :256])
    center = match.argmax(1)
    idx = torch.arange(256)
    positions = torch.stack([idx % 16, idx // 16], 1)
    near = torch.cdist(positions[center].float(), positions.float()) <= 2.26
    use = F.pad(near.float(), (0, 2), value=1)
    x = x.flatten(0, 1)
    a = (x.T @ x)[None]
    reg = 0.52 * torch.eye(258)
    # Solve small neighbourhoods, then store one dense linear projection.
    out = torch.zeros_like(use)
    b = targets.flatten(0, 1).T @ x
    for i, mask in enumerate(use.bool()):
        mat = (a[0] + reg)[mask][:, mask]
        out[i, mask] = torch.linalg.solve(mat, b[i, mask])
    return out


def targets():
    x, y = dataset("train")
    total = torch.zeros(2, 48, 243)
    n = torch.zeros(48)
    for z, t in zip(x.split(8), y.split(8), strict=True):
        idx = t[:, :, 4].long() * 6 + t[:, :, 2].long()
        centers = (t[:, :, :2] - torch.tensor([0.02, -0.16])) / 0.002
        grid = (centers[:, :, None] + offsets(t[:, :, 3]) - 79.5) / 80
        for camera in range(2):
            patch = F.grid_sample(
                (z[:, camera].float() / 255 - 0.55) * 3, grid, align_corners=False
            )
            rgb = patch.transpose(1, 2).flatten(2)
            total[camera].index_add_(0, idx.flatten(), rgb.flatten(0, 1))
        n += idx.flatten().bincount(minlength=48)
    if n.min() == 0:
        raise ValueError("Missing training illustrations")
    return (total / n[None, :, None]).unflatten(-1, (3, 81))


def encode(pixels):
    x = pixels - 0.35 * pixels.mean(-1, True)
    return F.normalize(x.flatten(1), dim=-1)


def by_command(pixels):
    # Archive order is (kit, piece, face). Cell batches use (kit, face, piece).
    return pixels.reshape(-1, 4, 6, 3, 24, 24).transpose(1, 2).flatten(0, 1)


def check_board(board, templates, novel=False):
    key, n, split = ("dogs-board", 6, 384) if novel else ("board", 12, 768)
    images, states = torch.load(ROOT / (key + ".pt"), weights_only=True)
    reference = templates[torch.arange(split, len(images)) % n]
    pairs = torch.stack([images[split:], reference], 2).flatten(0, 1)
    hit = torch.cat([board.compare(z) for z in pairs.split(48)]) > 0
    y = states[split:].flatten()
    rates = [float(hit[y == k].float().mean()) for k in range(7)]
    bad = float(hit[y >= 3].float().mean())
    print("board", rates, "wrong or empty", bad, flush=True)
    return rates[0] >= 0.94 and bad <= 0.01


@torch.no_grad()
def fit():
    data = torch.cat([prints(0), prints(1)])
    learned = []
    accepted = True
    for v in targets():
        w = projection(data, v)
        learned.append(w)
        pred = encode(F.linear(rows(data), w))
        match = (pred * encode(v)).sum(-1)
        print(
            "similarity mean and min",
            float(match.mean()),
            float(match.min()),
            flush=True,
        )
        accepted = accepted and match.mean().item() >= 0.93
    net = load(OUT / "k34.pt")
    b = net.brain.board
    ref = b.prototype.unflatten(1, (-1, 6)).transpose(0, 1).flatten(0, 2)
    torch.testing.assert_close(by_command(ref), b.prototype.transpose(0, 1))
    learned.append(projection(data, ref.flatten(2)))
    new = by_command(F.linear(rows(data), learned[-1]))
    passed = check_board(b, new) and accepted
    torch.save(learned, OUT / "k45.pt")
    print("gate", passed, checksum(OUT / "k45.pt"), flush=True)


@torch.no_grad()
def transfer(digest):
    path = OUT / "k45.pt"
    if checksum(path) != digest:
        raise ValueError("Incorrect print encoder")
    net = load(OUT / "k34.pt")
    data = rows(prints(2))
    w, v, p = torch.load(path, weights_only=True)
    for module, transform in [(net.brain.view, w), (net.act.attention, v)]:
        keys = module.appearance.keys
        extra = encode(F.linear(data, transform))
        module.appearance.keys = torch.nn.Parameter(torch.cat([keys, extra]))
    templates = by_command(F.linear(data, p))
    ok = check_board(net.brain.board, templates, True)
    x, y = dataset("trio-dev")
    scores, full = availability(net.brain.inventory, evidence(net.brain, x[:, 0], y))
    print("exact", scores, "full", full, flush=True)
    errors = pose(net.act.attention, x[:, 1], y)
    print("wrist", errors, flush=True)
    print("gate", ok and scores[2] >= 246 and errors[2][0] <= 19, flush=True)


if __name__ == "__main__":
    prepare()
    p = ArgumentParser()
    p.add_argument("--evaluate", metavar="SHA256")
    args = p.parse_args()
    if args.evaluate:
        transfer(args.evaluate)
    else:
        fit()
