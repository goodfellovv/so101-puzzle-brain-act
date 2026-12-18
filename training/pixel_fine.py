"""Estimate a supervised local embedding per piece and cross-fit its reliability."""

import torch
from torch.nn import functional as F

from brain_act.pixel import FineAlignment, load
from training.pixel_match import dataset


@torch.no_grad()
def fit(net, z, t, proto):
    for k in range(24):
        face, cell = divmod(k, 4)
        y = t[:, cell]
        sel = (y[:, 0] == face) & (y[:, 2] != 3)
        a = z[sel, cell]
        ref = proto[cell, face].expand_as(a)
        mat = net.inputs(torch.stack([a, ref], 1)).double()
        d = y[sel, 3:].double()
        target = torch.cat([d, d.abs(), d[:, :2].norm(dim=1, keepdim=True)], 1)
        beta = torch.linalg.solve(mat @ mat.T + 1.6 * torch.eye(len(mat)), target)
        net.projection[k].copy_(mat.T @ beta)


@torch.no_grad()
def features(board, net, images, labels, negative=False):
    x = images.flatten(0, 1)
    y = labels.flatten(0, 1)
    f = y[:, 0].long()
    c = torch.arange(len(f)) % 4
    if negative:
        f = (f + torch.randint(1, 6, (len(f),))) % 6
    pairs = torch.stack([x, board.prototype[c, f]], 1)
    init = board.compare(pairs)
    feat = torch.cat(
        [
            net.features(pairs[i : i + 48], (f * 4 + c)[i : i + 48], init[i : i + 48])
            for i in range(0, len(f), 48)
        ]
    )
    return feat, (y[:, 1].float() * (not negative)), y[:, 2]


def main():
    torch.manual_seed(837830)
    brain = load("checkpoints/pixel-v7.pt").brain
    x, y, tx, ty, a, b = dataset(brain)
    board = brain.board
    net = FineAlignment()
    result = []
    z = a[:-360]
    w = b[:-360]
    for fold in range(4):
        ids = torch.arange(len(z)) % 4 == fold
        fit(net, z[~ids], w[~ids], board.prototype)
        result.append(features(board, net, z[ids], w[ids]))
    fit(net, z, w, board.prototype)
    result.append(features(board, net, x, y))
    result.append(features(board, net, x[:400], y[:400], True))
    z, t, _ = [torch.cat(s) for s in zip(*result)]
    valid = [features(board, net, tx, ty), features(board, net, a[-360:], b[-360:])]
    print("examples", len(z), flush=True)
    opt = torch.optim.AdamW(net.confidence.parameters(), lr=0.009)
    best = 1e6
    for i in range(1400):
        batch = torch.randint(len(z), (192,))
        logit = net.confidence(z[batch]).flatten()
        loss = F.binary_cross_entropy_with_logits(
            logit, t[batch], pos_weight=torch.tensor(3.2)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 200 == 199:
            with torch.no_grad():
                scores = []
                for vz, vt, kind in valid:
                    pos = net.confidence(vz).flatten().sigmoid() > 0.72
                    truth = vt.bool()
                    scores.append(
                        [
                            int((truth & ~pos).sum()),
                            int((~truth & pos).sum()),
                            int((~truth & pos & (kind >= 3)).sum()),
                        ]
                    )
                print(i + 1, scores, flush=True)
                quality = sum(row[0] * 2 + row[1] for row in scores)
                if quality < best and sum(row[2] for row in scores) <= 2:
                    best = quality
                    torch.save(net.state_dict(), "checkpoints/pixel-fine.pt")
                if (
                    scores[0][0] <= 17
                    and scores[1][0] <= 21
                    and scores[0][1] <= 18
                    and scores[1][1] <= 77
                    and sum(row[2] for row in scores) <= 2
                ):
                    break


if __name__ == "__main__":
    main()
