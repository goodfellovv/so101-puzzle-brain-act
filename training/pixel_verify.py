"""Recalibrate the learned visual completion head using partially covered targets."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import load, tensor
from pixel_layout import set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy
from training.pixel_data import ROOT


@torch.no_grad()
def partial(m):
    s = PixelSim()
    rng = np.random.default_rng(90706)
    z = []
    y = []
    try:
        s.reset("scatter_0")
        cxy = np.stack([cell_xy(s, j) for j in range(4)])
        for i in range(720):
            s.reset("scatter_0")
            fruit = rng.integers(6)
            f = np.full(4, fruit)
            pos = cxy.copy()
            a = rng.uniform(-0.083, 0.083, 4)
            radius = rng.uniform(0, 0.00185, 4)
            bad = rng.choice([0, 1, 2, 3], 4, p=[0.56, 0.19, 0.16, 0.09])
            if i < 36:
                fruit = i % 6
                f[:] = fruit
                a *= 0.09
                radius *= 0.07
                bad[:] = 0
            radius[bad == 1] = rng.uniform(0.00205, 0.005, (bad == 1).sum())
            a[bad == 3] = rng.uniform(0.11, 1.55, (bad == 3).sum())
            theta = rng.uniform(0, 2 * np.pi, 4)
            pos += np.stack([np.cos(theta), np.sin(theta)], 1) * radius[:, None]
            pos[bad == 2] = [0.12, 0.1]
            set_cubes(s, pos, f, a)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            mujoco.mj_forward(s.model, s.data)
            z.append(m.board.cells(tensor(s.frames(["top"])["top"]))[0])
            y.append(np.stack([f, bad == 0, bad], 1))
    finally:
        s.close()
    return torch.stack(z), torch.tensor(np.array(y))


@torch.no_grad()
def old(m):
    rgb = np.load(ROOT / "board.npy", mmap_mode="c")
    y = torch.tensor(np.load(ROOT / "board_label.npy")).long()
    c = []
    for i in range(0, len(y), 32):
        top = torch.from_numpy(rgb[i : i + 32]).permute(0, 3, 1, 2).float() / 255
        c.append(m.board.cells(top))
    return torch.cat(c), y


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
            "P04 misses by class",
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
                torch.save(m.board.state_dict(), "checkpoints/pixel-board.pt")
                best = total


if __name__ == "__main__":
    recalibrate(load("checkpoints/pixel-v3.pt").brain)
