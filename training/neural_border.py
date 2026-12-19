"""Dense independent RGB supervision near the official cell tolerances."""

from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import load
from pixel_layout import set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy
from training.neural_readout import C
from training.pixel_verify import old, partial

DATA = Path("outputs/neural/border.pt")


@torch.no_grad()
def render(net):
    s = PixelSim()
    x, y = [], []
    try:
        s.reset("scatter_0")
        cells = np.stack([cell_xy(s, j) for j in range(4)])
        for seed, n in ((456337, 4800), (798223, 768)):
            rng = np.random.default_rng(seed)
            for i in range(n):
                s.reset("scatter_0")
                f = np.full(4, i % 6)
                theta = rng.uniform(-np.pi, np.pi, 4)
                size = rng.uniform(0.00005, 0.0031, 4)
                yaw = rng.uniform(-0.104, 0.104, 4)
                if i % 3 == 0:
                    yaw *= 0.45
                if i % 4 == 0:
                    size *= 0.59
                p = cells + size[:, None] * np.stack([np.cos(theta), np.sin(theta)], 1)
                ok = (size <= 0.002) & (np.abs(yaw) <= np.deg2rad(5))
                aux = np.stack([size * 500, yaw / np.deg2rad(5)], 1)
                if i % 4 == 1:
                    k = rng.integers(1, 4)
                    p[k:] = [0.124, 0.112]
                    ok[k:] = False
                    aux[k:, 0] = 4.0
                set_cubes(s, p, f, yaw)
                for name in CUBES:
                    s.data.joint(name + "_free").qpos[2] = 0.01994
                mujoco.mj_forward(s.model, s.data)
                top = (
                    torch.from_numpy(s.frames(["top"])["top"])
                    .permute(2, 0, 1)[None]
                    .float()
                    / 255
                )
                x.append(net.board.cells(top)[0])
                y.append(np.c_[f, ok, aux])
                if (i + 1) % 600 == 0:
                    print("render", seed, i + 1, flush=True)
    finally:
        s.close()
    z, zy = partial(net)
    a, ay = old(net)
    torch.save((torch.stack(x), torch.tensor(np.stack(y)).float(), a, ay, z, zy), DATA)


def datasets():
    b, y, a, ay, z, zy = torch.load(DATA, mmap=True, weights_only=True)
    ok = torch.arange(len(a) - 200) % 5 != 1
    x = torch.cat([a[:-200][ok], z[:-120], b[:-768]]).flatten(0, 1)
    t = torch.cat(
        [ay[:-200][ok, :, :2], zy[:-120, :, :2], y[:-768, :, :2].long()]
    ).flatten(0, 1)
    cx = torch.cat([a[-200:], z[-120:], b[-768:]]).flatten(0, 1)
    cy = torch.cat([ay[-200:], zy[-120:], y[-768:, :, :3].long()]).flatten(0, 1)
    return x, t, cx, cy


@torch.no_grad()
def measure(board, x, y):
    side, label, kind = y.T
    results = []
    for i, chunk in enumerate(x.split(256)):
        pos = torch.arange(len(chunk)) % 4
        proto = board.prototype[pos, side[i * 256 : i * 256 + len(chunk)]]
        results.append(board.compare(torch.stack([chunk, proto], 1)).sigmoid())
    p = torch.cat(results)
    misses = (p > 0.5) != label.bool()
    old_n = int(misses[:1280].sum())
    wrong = int((misses[:800] & ((kind[:800] == 3) | (kind[:800] == 6))).sum())
    target = label[1280:].bool()
    fn = int(((p[1280:] < 0.72) & target).sum())
    fp = int(((p[1280:] > 0.5) & ~target).sum())
    print(
        "old, swaps, false negative, false positive", old_n, wrong, fn, fp, flush=True
    )
    return old_n, wrong, fn, fp


def learn(net):
    m = net.brain.board
    x, t, cx, cy = datasets()
    _, _, base_n, base_p = measure(m, cx, cy)
    opt = torch.optim.AdamW(m.verify.parameters(), lr=0.002)
    for it in range(3000):
        idx = torch.randint(len(x), (192,))
        a = x[idx]
        face, label = t[idx].T
        other = torch.rand(len(a)) < 0.075
        side = (face + other * torch.randint(1, 6, (len(a),))) % 6
        b = m.prototype.detach()[idx % 4, side]
        logits = m.compare(torch.stack([a, b], 1))
        y = (label.bool() & ~other).float()
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(logits, y).backward()
        opt.step()
        if (it + 1) % 500 == 0:
            old_n, wrong, fn, fp = measure(m, cx, cy)
            if (
                old_n <= 54
                and wrong <= 1
                and fn <= base_n
                and fp <= base_p
                and fn + fp <= (base_n + base_p) * 0.75
            ):
                torch.save(net.state_dict(), C + "border.pt")
                return
            if it == 1999:
                opt.param_groups[0]["lr"] = 0.0005


if __name__ == "__main__":
    torch.manual_seed(343351)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "patient.pt")
    if not DATA.exists():
        render(net.brain)
    learn(net)
