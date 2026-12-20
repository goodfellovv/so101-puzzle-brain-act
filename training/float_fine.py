"""Diagnostic training of the high-resolution wrist regression on development images."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.adapted import load
from training.float_contact import collect
from training.float_data import BASE, DATA, OUT


def network():
    return nn.Sequential(
        nn.Unflatten(1, (1, 48, 40)),
        nn.Conv2d(1, 12, 4, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 24, 4, 2, 1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, 1, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(24 * 12 * 10, 48),
        nn.GELU(),
        nn.Linear(48, 1),
    )


def run():
    torch.set_num_threads(1)
    torch.manual_seed(189513)
    torch.backends.nnpack.set_flags(False)
    if not (DATA / "hand_test.pt").is_file():
        collect(load(BASE).act, fine_test=True)
    _, (original, truth) = torch.load(DATA / "inhand.pt", weights_only=True)
    old, b, a = torch.load(DATA / "hand_test.pt", weights_only=True)
    assert torch.equal(truth, b)
    print(
        "control",
        len(b),
        "max input change",
        float((original - old).abs().max()),
        flush=True,
    )
    _, y, x = torch.load(DATA / "hand_aug.pt", weights_only=True)
    x, a = [(z.float() / 255 - 0.4) * 3 for z in [x, a]]
    first = np.repeat(np.load("data/D048.npz")["meta"][:, 1] == 9, 16)
    m = network()

    @torch.no_grad()
    def metrics():
        d = (torch.cat([m(v).flatten() for v in a.split(64)]) - b).abs().numpy()
        return np.array(
            [
                np.median(d),
                np.percentile(d[~first], 95),
                np.percentile(d[first], 95),
                np.sum(d > 0.7),
            ]
        )

    best = np.inf
    opt = torch.optim.AdamW(m.parameters(), lr=0.0017)
    last = 0
    for step in range(1, 2401):
        ids = torch.randint(len(y), (64,))
        loss = F.smooth_l1_loss(m(x[ids]).flatten(), y[ids], beta=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (650, 1250, 1800):
            opt.param_groups[0]["lr"] *= 0.40
        if step % 100 == 0:
            z = metrics()
            score = z[0] + z[1] + 0.28 * z[2] + 0.002 * z[3]
            print(step, z, flush=True)
            passed = (z[:3] < [0.17, 0.65, 1.60]).all()
            if score < best or passed:
                torch.save(m.state_dict(), OUT / "fine.pt")
                best = score
                last = step
            if passed or step - last >= 1000:
                break


if __name__ == "__main__":
    run()
