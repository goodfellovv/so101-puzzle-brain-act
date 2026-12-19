"""Convolutional confirmation of a candidate cell from paired top-camera crops."""

import torch
from torch.nn import functional as F

from brain_act.neural import LocalBoard, load
from training.neural_border import datasets, measure
from training.neural_readout import C


def fit(m):
    x, t, cx, cy = datasets()
    opt = torch.optim.AdamW(m.verify.parameters(), lr=0.002)
    for it in range(3200):
        idx = torch.randint(len(x), (96,))
        a = x[idx]
        face, label = t[idx].T
        other = torch.rand(len(a)) < 0.08
        side = (face + other * torch.randint(1, 6, (len(a),))) % 6
        b = m.prototype.detach()[idx % 4, side]
        logits = m.compare(torch.stack([a, b], 1))
        y = (label.bool() & ~other).float()
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=torch.tensor(1.7)
        ).backward()
        opt.step()
        if (it + 1) % 200 == 0:
            print(it + 1, flush=True)
            old_n, wrong, fn, fp = measure(m, cx, cy)
            if (
                old_n <= 54
                and wrong <= 1
                and fn <= 152
                and fp <= 348
                and fn + fp <= 375
            ):
                torch.save(m.verify.state_dict(), C + "local.pt")
                return
            if it in (1599, 2399):
                opt.param_groups[0]["lr"] *= 0.35


if __name__ == "__main__":
    torch.manual_seed(446191)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "patient.pt")
    board = LocalBoard()
    board.prototype = net.brain.board.prototype
    fit(board)
