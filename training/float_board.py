"""Fit a location-conditioned verification head; all image projection labels stay here."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import FreeBoard
from training.float_data import BOUNDS, DATA, OUT, grids


def windows(m):
    p = np.random.default_rng(49100).uniform(*BOUNDS, (32, 2))
    w = np.linalg.lstsq(
        np.c_[p, np.ones(len(p))], grids(p).reshape(len(p), -1), rcond=None
    )[0]
    m.window.weight.data.copy_(torch.from_numpy(w[:2].T))
    m.window.bias.data.copy_(torch.from_numpy(w[2]))


def fit():
    torch.set_num_threads(1)
    torch.manual_seed(102619)
    torch.backends.nnpack.set_flags(False)
    m = FreeBoard()
    windows(m)
    samples, y, n = torch.load(DATA / "judge.pt", weights_only=True, mmap=True)
    m.prototype.data.copy_(
        samples[:72].float().view(12, 6, 4, 3, 24, 24).mean(0).transpose(0, 1) / 255
    )
    x = samples.flatten(0, 1)
    f, t = y.flatten(0, 1).T

    def pairs(ids, side):
        a = x[ids].float() / 255
        b = m.prototype.detach()[ids % 4, side]
        return torch.stack([a, b], 1)

    @torch.no_grad()
    def metrics():
        ids = torch.arange(n * 4, len(x))
        score = torch.cat([m.compare(pairs(k, f[k])).sigmoid() for k in ids.split(96)])
        typ = t[ids]
        counts = [
            (int((score[typ == j] > 0.72).sum()), int((typ == j).sum()))
            for j in range(6)
        ]
        tp = float((score[typ == 0] > 0.72).float().mean())
        fp = float((score[typ >= 3] > 0.5).float().mean())
        acc = float(((score > 0.72) == (typ == 0)).float().mean())
        print(
            "cells ready/offset/yaw/face/empty/swap",
            counts,
            "true positive, false (gross), accuracy",
            np.round([tp, fp, acc], 5),
            flush=True,
        )
        return tp, fp, acc

    opt = torch.optim.AdamW(m.verify.parameters(), lr=0.002)
    best = -1
    for i in range(3000):
        ids = torch.randint(n * 4, (96,))
        other = torch.rand(96) < 0.09
        side = (f[ids] + other * torch.randint(1, 6, (96,))) % 6
        data = pairs(ids, side)
        occlude = torch.rand(96) < 0.065
        mask = occlude[:, None, None, None] & (
            torch.arange(24)[None, None, None, :] < torch.randint(11, 25, (96, 1, 1, 1))
        )
        data[:, 0] = torch.where(mask, torch.rand_like(data[:, 0]) * 0.18, data[:, 0])
        target = ((t[ids] == 0) & ~other & ~occlude).float()
        logits = m.compare(data)
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(1.7)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i + 1) % 200 == 0:
            print("step", i + 1, flush=True)
            tp, fp, acc = metrics()
            score = tp + acc - 5 * fp
            if score > best:
                torch.save(m.state_dict(), OUT / "board.pt")
                best = score
            if tp > 0.95 and fp < 0.01 and acc > 0.90:
                torch.save(m.state_dict(), OUT / "board.pt")
                break
        if i in (1399, 2199):
            opt.param_groups[0]["lr"] *= 0.35


if __name__ == "__main__":
    fit()
