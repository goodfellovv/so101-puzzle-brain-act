"""Attention ablation on non-test observations in the pixel workspace."""

import mujoco
import numpy as np
import torch

from brain_act.pixel import load, tensor
from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy, face_yaw, top_face
from training.pixel_data import ROOT


def observations(s, n=128):
    pos = np.stack([cell_xy(s, j) for j in range(4)])
    q = np.load(ROOT / "lattice.npz")["q"]
    pairs = []
    labels = []
    rng = np.random.default_rng(945318)
    for i in range(n):
        c = i % 4
        for j in range(20):
            p, f, a = sample(647351, 20 * i + j)
            if np.linalg.norm(pos - p[c], axis=1).min() > 0.058:
                break
        ids = np.arange(4) != c
        p[ids] = pos[ids] + rng.normal(0, 0.00048, (3, 2))
        f[ids] = i // 4 % 6
        a[ids] = rng.normal(0, 0.02, 3)
        s.reset("scatter_0")
        set_cubes(s, p, f, a)
        for name in CUBES:
            s.data.joint(name + "_free").qpos[2] = 0.01994
        frames = []
        for qq in q:
            s.data.qpos[:6] = qq
            mujoco.mj_forward(s.model, s.data)
            frames.append(tensor(s.frames(["wrist"])["wrist"]))
        pairs.append(torch.cat(frames))
        labels.append(np.c_[p / 0.002 - [10, -80], f, a])
    return torch.stack(pairs), torch.tensor(np.array(labels)).float()


def metrics(m, pairs, labels, selector):
    out = []
    for i in range(0, len(pairs), 8):
        out.append(m.candidates(pairs[i : i + 8]))
    xy, a, logits = [torch.cat(s) for s in zip(*out)]
    for temp in (1.5, 4.0, 8.0):
        att = (logits.transpose(1, 2) * temp).softmax(-1)
        p = att @ xy
        rot = att @ a
        err = (p - labels[:, :, :2]).norm(dim=-1)[selector] * 2
        da = (
            (torch.atan2(rot[:, :, 1], rot[:, :, 0]) - labels[:, :, 3] * 4)
            .cos()
            .clamp(-1, 1)
            .acos()[selector]
            * 45
            / torch.pi
        )
        ok = ((err < 3) & (da < 10)).sum().item()
        print(
            "temperature",
            temp,
            ok,
            err.numel(),
            "median",
            round(float(err.median()), 2),
            "max",
            round(float(err.max()), 2),
            "deg",
            round(float(da.median()), 2),
            flush=True,
        )


@torch.no_grad()
def main():
    m = load("checkpoints/pixel-v4.pt").act.attention
    pairs = (
        torch.from_numpy(np.load(ROOT / "wrist.npy", mmap_mode="c")[-64:])
        .permute(0, 1, 4, 2, 3)
        .float()
        / 255
    )
    labels = torch.tensor(np.load(ROOT / "labels.npy")[-64:]).float()
    metrics(m, pairs, labels, slice(None))
    del pairs
    s = PixelSim()
    try:
        log = np.load("outputs/pixel/v4dev1.npz")
        frames = []
        s.reset("scatter_0")
        for k in (2600, 2640):
            s.data.qpos[:] = log["qpos"][k]
            mujoco.mj_forward(s.model, s.data)
            frames.append(tensor(s.frames(["wrist"])["wrist"]))
        cube = s.data.body(CUBES[3])
        lab = torch.tensor(
            np.r_[cube.xpos[:2] / 0.002 - [10, -80], 0, face_yaw(cube, top_face(cube))]
        ).view(1, 1, 4)
        metrics(m, torch.stack(frames, 1), lab, (0, 3))
        x, y = observations(s)
        metrics(m, x, y, (torch.arange(len(x)), torch.arange(len(x)) % 4))
    finally:
        s.close()


if __name__ == "__main__":
    main()
    bundle = torch.load("checkpoints/pixel-v4.pt", weights_only=True)
    bundle["temperature"] = 8.0
    torch.save(bundle, "checkpoints/pixel-v5.pt")
