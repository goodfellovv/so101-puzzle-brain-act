"""Learn a top-camera observation of withdrawal from development and synthetic poses."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import mlp
from pixel_render import PixelSim
from training.neural_readout import C


def collect():
    sim = PixelSim()
    rng = np.random.default_rng(501725)
    q = np.load("outputs/neural/dev-n13/dev0.npz")["qpos"][:2922]
    hold = np.load("outputs/neural/dev-n13/dev1.npz")["qpos"]
    home = q[0, :6]
    data = []
    try:
        for i in range(1280):
            test = i >= 1024
            if (i % 2) == 0:
                a = hold if test else q
                sim.data.qpos[:] = a[rng.integers(len(a))]
                sim.data.qpos[:6] = home + rng.normal(0, 0.006, 6)
            else:
                a = hold[:2960] if test else q
                z = a[rng.integers(len(a))]
                while np.max(abs(z[:6] - home)) < 0.2:
                    z = a[rng.integers(len(a))]
                sim.data.qpos[:] = z
            mujoco.mj_forward(sim.model, sim.data)
            x = torch.tensor(sim.frames(["top"])["top"]).permute(2, 0, 1).float() / 255
            data.append(F.avg_pool2d(x, 10).flatten())
    finally:
        sim.close()
    return torch.stack(data), torch.arange(len(data)) % 2


def train():
    torch.manual_seed(309041)
    x, y = collect()
    m = mlp(3 * 24 * 32, 48, 2)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    for i in range(400):
        j = torch.randint(1024, (64,))
        pred = m(x[j])
        loss = F.cross_entropy(pred, y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 49:
            with torch.no_grad():
                p = m(x[1024:]).softmax(1)
                ok = p.argmax(1) == y[1024:]
                print(
                    i + 1,
                    int(ok.sum()),
                    "of 256",
                    p[::2, 0].median().item(),
                    p[1::2, 0].max().item(),
                    flush=True,
                )
                if int(ok.sum()) >= 253 and p[::2, 0].median() > 0.98:
                    torch.save(m.state_dict(), C + "idle.pt")
                    return
    raise RuntimeError("idle validation failed")


if __name__ == "__main__":
    train()
