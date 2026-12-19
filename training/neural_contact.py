"""Supervised in-hand image control and teacher labels from training demonstrations."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Contact
from training.pixel_data import ROOT
from training.pixel_grasp import curriculum


def vision(m):
    z = np.load(ROOT / "hand.npz")
    x = torch.from_numpy(z["rgb"]).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(z["label"][:, :2]).float()
    opt = torch.optim.AdamW([*m.read.parameters(), *m.shift.parameters()], lr=0.003)
    best = 0
    for i in range(400):
        idx = torch.randint(840, (80,))
        z = x[idx]
        pred, shift = m.vision(z)
        loss = F.cross_entropy(pred, y[idx, 0].long()) + F.smooth_l1_loss(
            shift[:, 0], y[idx, 1]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 49:
            with torch.no_grad():
                logits, d = m.vision(x[840:])
                ok = int((logits.argmax(1) == y[840:, 0]).sum())
                error = float((d[:, 0] - y[840:, 1]).abs().median())
                print(i, ok, "/280", error, "mm")
                if ok - error * 10 > best:
                    best = ok - error * 10
                    torch.save(m.state_dict(), "checkpoints/neural/contact.pt")
                if ok == 280 and error < 0.4:
                    break
        if i == 199:
            opt.param_groups[0]["lr"] = 0.001


if __name__ == "__main__":
    torch.manual_seed(381256)
    m = Contact()
    curriculum(m, robust=True)
    vision(m)
