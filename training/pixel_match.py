"""Generate and validate hard boundary examples for the brain's cell verifier."""

from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import Match, load, tensor
from pixel_layout import set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy
from training.pixel_verify import old, partial


@torch.no_grad()
def near(m):
    s = PixelSim()
    rng = np.random.default_rng(998238)
    data = []
    try:
        s.reset("scatter_0")
        cells = np.stack([cell_xy(s, j) for j in range(4)])
        for i in range(2400):
            s.reset("scatter_0")
            f = np.full(4, rng.integers(6))
            theta = rng.uniform(-np.pi, np.pi, 4)
            r = rng.uniform(0, 1.94, 4)
            yaw = rng.uniform(-4.75, 4.75, 4)
            kind = rng.choice(4, 4, p=[0.58, 0.21, 0.11, 0.10])
            r[kind == 1] = rng.uniform(2.06, 5.5, (kind == 1).sum())
            yaw[kind == 2] = rng.choice([-1, 1], (kind == 2).sum()) * rng.uniform(
                5.2, 15, (kind == 2).sum()
            )
            d = r[:, None] * np.stack([np.cos(theta), np.sin(theta)], -1)
            p = cells + d / 1000
            p[kind == 3] = [0.14, -0.12]
            set_cubes(s, p, f, np.radians(yaw))
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            mujoco.mj_forward(s.model, s.data)
            patch = m.board.cells(tensor(s.frames(["top"])["top"]))[0]
            data.append(
                (patch, torch.tensor(np.c_[f, kind == 0, kind, d / 2, yaw / 5]).float())
            )
            if i % 600 == 599:
                print("data", i + 1, flush=True)
    finally:
        s.close()
    return [torch.stack(z) for z in zip(*data)]


def dataset(brain):
    store = Path("outputs/pixel/match.pt")
    if store.exists():
        return torch.load(store, weights_only=True)
    x, y = old(brain)
    z, l = partial(brain)
    a, b = near(brain)
    train_x = torch.cat([x[:-200][torch.arange(len(x) - 200) % 5 != 1], z[:-120]])
    train_y = torch.cat([y[:-200][torch.arange(len(y) - 200) % 5 != 1], l[:-120]])
    test_x = torch.cat([x[-200:], z[-120:]])
    test_y = torch.cat([y[-200:], l[-120:]])
    result = [train_x, train_y, test_x, test_y, a, b]
    torch.save(result, store)
    return result


@torch.no_grad()
def metrics(verify, x, y, proto):
    x, y = x.flatten(0, 1), y.flatten(0, 1)
    pos = torch.arange(len(x)) % 4
    pair = torch.stack([x, proto[pos, y[:, 0].long()]], 1)
    p = torch.cat([verify(z) for z in pair.split(128)]).sigmoid()
    t = y[:, 1].bool()
    pred = p > 0.72
    return [
        int((t & ~pred).sum()),
        int((~t & pred).sum()),
        int((~t & pred & (y[:, 2] >= 3)).sum()),
    ]


def train():
    torch.manual_seed(89921)
    brain = load("checkpoints/pixel-v7.pt").brain
    proto = brain.board.prototype.detach()
    x, y, tx, ty, a, b = dataset(brain)
    sets = [(tx, ty), (a[-360:], b[-360:])]
    before = np.array([metrics(brain.board.compare, xx, yy, proto) for xx, yy in sets])
    print("original miss, false, wrong", before.tolist(), flush=True)
    z = torch.cat([a[:-360], x]).flatten(0, 1)
    t = torch.cat([b[:-360], F.pad(y, (0, 3))]).flatten(0, 1)
    n = 4 * (len(a) - 360)
    net = Match()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    best = 1e6
    for i in range(1200):
        batch = torch.cat([torch.randint(n, (64,)), torch.randint(n, len(z), (32,))])
        face, ok, kind = t[batch, :3].T
        obs = z[batch].clone()
        side = (
            face
            + torch.where(
                torch.rand(len(batch)) < 0.09, torch.randint(1, 6, (len(batch),)), 0
            )
        ).long() % 6
        block = torch.rand(len(batch)) < 0.07
        mask = block[:, None, None, None] & (
            torch.arange(24)[None, None, None, :]
            < torch.randint(10, 25, (len(batch), 1, 1, 1))
        )
        obs = torch.where(mask, torch.rand_like(obs) * 0.12, obs)
        right = ok.bool() & (face == side) & ~block
        paired = torch.stack([obs, proto[batch % 4, side]], 1)
        pred = net(paired)
        trainpose = (batch < n) & (kind != 3) & ~block & (face == side)
        aux = F.smooth_l1_loss(pred[trainpose, 1:], t[batch, 3:][trainpose])
        loss = (
            F.binary_cross_entropy_with_logits(
                pred[:, 0], right.float(), pos_weight=torch.tensor(3.0)
            )
            + aux
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (699, 999):
            opt.param_groups[0]["lr"] *= 0.35
        if i % 200 == 199:
            after = np.array(
                [
                    metrics(lambda pair: net(pair)[:, 0], xx, yy, proto)
                    for xx, yy in sets
                ]
            )
            print(i + 1, after.tolist(), flush=True)
            score = (after[:, :2] * [1.0, 1.4]).sum()
            if score < best and after[:, 2].sum() <= before[:, 2].sum():
                torch.save(net.state_dict(), "checkpoints/pixel-match.pt")
                best = score
            if (after[:, 0] * 2 <= before[:, 0]).all() and (
                after[:, 1:] <= before[:, 1:]
            ).all():
                break


if __name__ == "__main__":
    train()
