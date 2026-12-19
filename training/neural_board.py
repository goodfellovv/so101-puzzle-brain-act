"""Fit the top camera verification network from randomly initialized parameters."""

from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Board
from training.neural_readout import C
from training.pixel_brain import verify
from training.pixel_data import ROOT
from training.pixel_progress import train as fit_motion
from training.pixel_verify import old, partial


def recalibrate(m):
    torch.manual_seed(75598)
    z, zy = partial(m)
    cells, y = old(m)
    test_x = torch.cat([cells[-200:], z[-120:]]).flatten(0, 1)
    test_y = torch.cat([y[-200:], zy[-120:]]).flatten(0, 1)
    ix = torch.arange(len(cells) - 200) % 5 != 1
    x = torch.cat([cells[:-200][ix], z[:-120]]).flatten(0, 1)
    f, t, _ = torch.cat([y[:-200][ix], zy[:-120]]).flatten(0, 1).T
    pos = torch.arange(len(x)) % 4

    @torch.no_grad()
    def metrics():
        gt, ok, kind = test_y.T
        score = m.board.compare(
            torch.stack([test_x, m.board.prototype[torch.arange(len(gt)) % 4, gt]], 1)
        ).sigmoid()
        err = (score > 0.5) != ok.bool()
        counts = [int(err[:800][kind[:800] == k].sum()) for k in range(7)]
        print(
            "N07 misses by class",
            counts,
            "partial error",
            int(err[800:].sum()),
            "positive below .8",
            int(((score < 0.8) & ok.bool()).sum()),
            flush=True,
        )
        return int(err[:800].sum()), int(err.sum()), sum(counts[k] for k in [3, 6])

    start = metrics()
    with torch.no_grad():
        proto = z[:36].reshape(6, 6, 4, 3, 24, 24).mean(0).transpose(0, 1)
        m.board.prototype.copy_(proto)
    opt = torch.optim.AdamW(m.board.verify.parameters(), lr=0.002)
    best = start[1]
    for i in range(800):
        idx = torch.randint(len(x), (128,))
        b = x[idx].clone()
        side = (
            f[idx]
            + torch.where(
                torch.rand(len(idx)) < 0.1, torch.randint(1, 6, (len(idx),)), 0
            )
        ) % 6
        right = t[idx].bool() & (side == f[idx])
        # Hand occlusions and off-goal appearances are hard negatives.
        block = torch.rand(128) < 0.12
        axis = torch.arange(24)[None, None, None, :]
        mask = block[:, None, None, None] & (
            axis < torch.randint(10, 25, (128, 1, 1, 1))
        )
        b = torch.where(mask, torch.rand_like(b) * 0.15, b)
        target = right & ~block
        pred = m.board.compare(
            torch.stack([b, m.board.prototype.detach()[pos[idx], side]], 1)
        )
        loss = F.binary_cross_entropy_with_logits(pred, target.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 200 == 199:
            miss, total, wrong = metrics()
            if miss < start[0] and total < best and wrong <= 1:
                torch.save(m.board.state_dict(), C + "board.pt")
                best = total


if __name__ == "__main__":
    torch.manual_seed(65542)
    m = SimpleNamespace(board=Board())
    m.board.boxes.data.copy_(torch.from_numpy(np.load(ROOT / "top_grid.npz")["boxes"]))
    verify(m)
    fit_motion(m)
    torch.save(m.board.state_dict(), C + "board.pt")
    recalibrate(m)
