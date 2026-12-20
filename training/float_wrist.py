"""Refine the learned ACT contact encoder on additional training images."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.adapted import load
from training.float_contact import collect
from training.float_data import BASE, DATA, OUT


def run():
    torch.set_num_threads(1)
    torch.manual_seed(850327)
    torch.backends.nnpack.set_flags(False)
    act = load(BASE).act
    if not (DATA / "hand_aug.pt").is_file():
        collect(act, extended=True)
    (x, y), (a, b) = torch.load(DATA / "inhand.pt", weights_only=True)
    u, v, _ = torch.load(DATA / "hand_aug.pt", weights_only=True)
    x, y = torch.cat([x, u]), torch.cat([y, v])
    print("training", len(x), "validation", len(a), flush=True)
    first = np.repeat(np.load("data/D048.npz")["meta"][:, 1] == 9, 16)
    m = act.contact.shift
    m.load_state_dict(torch.load(OUT / "shift.pt", weights_only=True))

    @torch.no_grad()
    def metrics():
        d = (m(a).flatten() - b).abs().numpy()
        return np.array(
            [
                np.median(d),
                np.percentile(d[~first], 95),
                np.percentile(d[first], 95),
                np.sum(d > 0.7),
            ]
        )

    def score(p):
        return p[0] + p[1] + 0.28 * p[2] + 0.002 * p[3]

    start = metrics()
    best = score(start)
    print("start p50, regrasp95, initial95, over.7", start, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0009)
    last = 0
    for step in range(1, 2401):
        ids = torch.randint(len(y), (128,))
        loss = F.smooth_l1_loss(m(x[ids]).flatten(), y[ids], beta=0.22)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (500, 1100, 1800):
            opt.param_groups[0]["lr"] *= 0.45
        if step % 200 == 0:
            z = metrics()
            print(step, z, flush=True)
            passed = (z[:3] < [0.17, 0.65, 1.60]).all()
            if score(z) < best or passed:
                torch.save(m.state_dict(), OUT / "varied.pt")
                best = score(z)
                last = step
            if passed or step - last >= 1000:
                break


if __name__ == "__main__":
    run()
