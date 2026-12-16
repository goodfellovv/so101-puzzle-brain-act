"""Group-held-out training check, one view for each cube and each orientation."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.hand import HandEncoder, hand_pixels


def train():
    torch.manual_seed(89001)
    rgb = np.load("data/vla/hand.npz")["images"]
    assert rgb.shape[:3] == (6, 4, 24)
    x = torch.stack([hand_pixels(i) for i in rgb.reshape(-1, 120, 160, 3)])
    y = torch.arange(24).repeat(24)
    model = HandEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for i in range(160):
        idx = torch.randperm(480)[:96]
        p = x[idx]
        shift = torch.randint(-3, 4, (2,)).tolist()
        p = p.roll(shift, (2, 3))
        pred = model(p)
        opt.zero_grad()
        F.cross_entropy(pred, y[idx]).backward()
        opt.step()
        if i % 10 == 9:
            with torch.no_grad():
                logits = model(x)
                errors = logits.argmax(1) != y
                print(
                    "iteration",
                    i + 1,
                    "train errors",
                    int(errors[:-96].sum()),
                    "held-out",
                    96 - int(errors[-96:].sum()),
                    "/ 96",
                )
                if not errors.any():
                    break
    torch.save(model.state_dict(), "checkpoints/V01.pt")
    print("held-out missed", errors[-96:].nonzero().flatten().tolist())


if __name__ == "__main__":
    train()
