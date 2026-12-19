"""Partial-assembly false positives on simulation development images."""

import mujoco
import numpy as np
import torch

from brain_act.neural import hard, load
from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy
from training.neural_priority import SITES
from training.neural_probe import image
from training.neural_readout import C


def partial(s, n=256, seed=931675):
    cells = np.array([cell_xy(s, j) for j in range(4)])
    rng = np.random.default_rng(seed)
    for i in range(n):
        k = 1 + i % 3
        for j in range(200):
            p, f, a = sample(seed, i * 200 + j)
            if np.min(np.abs(p[k:] - [0.24, 0]).max(1)) > 0.080:
                break
        p[:k] = cells[:k] + rng.uniform(-0.00065, 0.00065, (k, 2))
        f[:k] = i // 3 % 6
        a[:k] = rng.uniform(-0.02, 0.02, k)
        s.reset("scatter_0")
        set_cubes(s, p, f, a)
        for key in CUBES:
            s.data.joint(key + "_free").qpos[2] = 0.01994
        mujoco.mj_forward(s.model, s.data)
        yield p, f, a, k


def attention(vision, pair):
    att, ix, h, _ = vision(pair)
    xy = att @ (SITES[ix] + h[:, :, 1:3] * 0.008)
    return att, ix, xy


@torch.no_grad()
def check(net):
    s = PixelSim()
    m = net.brain
    try:
        log = np.load("outputs/neural/dev-n41/dev6.npz")
        rgb = []
        for t in (2570, 2610, 2650):
            s.data.qpos[:] = log["qpos"][t]
            mujoco.mj_forward(s.model, s.data)
            frames = s.frames()
            rgb.append(image(frames["wrist"]))
            if t == 2570:
                x = image(frames["top"])
                a, ix, xy = attention(m.view, x[:, None].expand(-1, 2, -1, -1, -1))
                visual = a @ m.temporary.visual(ix)
                scores = m.board(x, torch.eye(6)[3:4])
                request = m.temporary.request(
                    torch.cat([visual[:, :, 0], scores, torch.zeros_like(scores)], 1)
                )
                print(
                    "top",
                    xy.numpy().round(4),
                    "scores",
                    scores.numpy().round(3),
                    "request",
                    request.numpy().round(2),
                    flush=True,
                )
        a, ix, xy = attention(net.act.attention, torch.stack(rgb[1:], 1))
        print("wrist", xy.numpy().round(4), flush=True)
        rows = []
        for p, f, _, k in partial(s):
            x = image(s.frames(["top"])["top"])
            a, ix, xy = attention(m.view, x[:, None].expand(-1, 2, -1, -1, -1))
            visual = a @ m.temporary.visual(ix)
            scores = m.board(x, torch.eye(6)[[f[0]]])
            skip = torch.zeros_like(scores)
            choice = hard(
                m.select(
                    torch.cat([(a @ m.occupation(ix)).flatten(1), scores, skip], 1)
                )
            )
            obj, cell = m.temporary(visual, scores, skip, choice)
            dist = np.linalg.norm(xy[0].numpy() - p, axis=1)
            rows.append(
                [int(obj.argmax() != k), int(cell.argmax() >= 4), int(dist[k] > 0.003)]
            )
        print(
            "bad identity, temporary, wrong focus /256",
            np.sum(rows, axis=0),
            flush=True,
        )
        return np.sum(rows, axis=0)
    finally:
        s.close()


if __name__ == "__main__":
    torch.backends.nnpack.set_flags(False)
    check(load(C + "reposition.pt"))
