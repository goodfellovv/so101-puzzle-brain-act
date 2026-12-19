"""DAgger observation from development plus synthetic top-view supervision."""

import mujoco
import numpy as np
import torch

from brain_act.neural import load
from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy, face_yaw, top_face
from training.neural_readout import C
from training.neural_refine import updates


@torch.no_grad()
def collect(m, count=640, seed=660192):
    s = PixelSim()
    rng = np.random.default_rng(952580)
    rgb = []
    truth = []
    try:
        s.reset("scatter_0")
        cells = np.stack([cell_xy(s, j) for j in range(4)])
        dev = np.load("outputs/neural/dev-n13/dev1.npz")["qpos"][949]
        for i in range(count + 96 + 1):
            s.reset("scatter_0")
            if i == count + 96:
                s.data.qpos[:] = dev
            else:
                p, f, a = sample(525478, i - count) if i >= count else sample(seed, i)
                if i < count and i % 3 == 0:
                    c = i % 4
                    if (
                        min(
                            np.linalg.norm(cells[c] - v)
                            for j, v in enumerate(p)
                            if j != c
                        )
                        > 0.060
                    ):
                        p[c] = cells[c] + rng.normal(0, 0.00048, 2)
                        a[c] = rng.normal(0, 0.02)
                set_cubes(s, p, f, a)
                for name in CUBES:
                    s.data.joint(name + "_free").qpos[2] = 0.01994
            mujoco.mj_forward(s.model, s.data)
            bodies = [s.data.body(n) for n in CUBES]
            truth.append(
                [
                    [
                        b.xpos[0] / 0.002 - 10,
                        b.xpos[1] / 0.002 + 80,
                        top_face(b),
                        face_yaw(b, top_face(b)),
                    ]
                    for b in bodies
                ]
            )
            top = (
                torch.from_numpy(s.frames(["top"])["top"])
                .permute(2, 0, 1)[None]
                .float()
                / 255
            )
            img = m.fuse(top[:, None].expand(-1, 2, -1, -1, -1))
            rgb.append(torch.round(img[0] * 255).byte())
    finally:
        s.close()
    return torch.stack(rgb), torch.tensor(np.array(truth)).float()


@torch.no_grad()
def measure(m, val, y):
    results = []
    grid = (
        torch.stack(
            torch.meshgrid(torch.arange(34), torch.arange(34), indexing="xy"), -1
        ).reshape(-1, 2)
        * 4
        + 13.5
    )
    for z in val.split(8):
        att, ix, h = m.sparse((z.float() / 255 - 0.55) * 3)
        results.append(att @ (grid[ix] + 4 * h[:, :, 1:3]))
    err = 2 * (torch.cat(results) - y[:, :, :2]).norm(dim=-1)
    n = int((err[:-1] < 3).sum())
    print(
        n,
        "/384",
        float(err[:-1].median()),
        "hard",
        err[-1].numpy().round(2),
        flush=True,
    )
    return n, bool((err[-1] < 3).all())


def train():
    torch.manual_seed(315700)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "n16.pt")
    m = net.brain.view
    x, y = collect(m)
    base, _ = measure(m, x[640:], y[640:])
    examples = torch.cat([torch.arange(640), torch.full((18,), 736)])
    for i in updates(m, x[examples], y[examples], 500):
        print(i + 1, flush=True)
        n, fixed = measure(m, x[640:], y[640:])
        if n >= max(base, 370) and fixed:
            torch.save(net.state_dict(), C + "n17.pt")
            return
    raise RuntimeError("top attention validation failed")


if __name__ == "__main__":
    train()
