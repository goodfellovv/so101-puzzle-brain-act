"""Supervised training crops for a variable, unmarked destination."""

from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn.functional import grid_sample

from brain_act.adapted import load
from floating_scene import remove_tape
from pixel_layout import layout, set_cubes
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CELL_CENTERS, CUBES

DATA = Path("data/float")
OUT = Path("checkpoints/float")
BASE = "checkpoints/robust/policy.pt"
# Envelope for the independent training distribution. Units are metres.
BOUNDS = np.array([[0.188, -0.09], [0.245, 0.09]])


def grids(center):
    t = (np.arange(24) + 0.5 - 12) * 0.002
    mesh = np.stack(np.meshgrid(t, -t), -1)
    xy = (
        center[..., None, None, None, :]
        + np.array(CELL_CENTERS)[:, None, None, :]
        + mesh
    )
    return (xy - [0.20375, 0.0018]) * (120 / np.tan(np.pi / 12) / 0.58006) / [160, -120]


def pose(s, c, f, a):
    set_cubes(s, c, f, a)
    for k in CUBES:
        s.data.joint(k + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(s.model, s.data)


def frame(s):
    return (
        torch.from_numpy(s.frames(["top"])["top"]).permute(2, 0, 1)[None].float() / 255
    )


@torch.inference_mode()
def generate(n=4800, v=768):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    DATA.mkdir(exist_ok=True, parents=True)
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    adapt = load(BASE).brain.adapt
    samples = torch.empty((n + v, 4, 3, 24, 24), dtype=torch.uint8)
    labels = []
    codes = []
    try:
        layout(s, 811965, 0, "яблоко")
        for i in range(n + v):
            seed = 964824 if i < n else 975342
            rng = np.random.default_rng([seed, i])
            center = rng.uniform(*BOUNDS)
            face = i % 6
            f = np.full(4, face)
            r = rng.uniform(0, 0.00185, 4)
            angle = rng.uniform(-np.pi, np.pi, 4)
            yaw = rng.uniform(-0.064, 0.064, 4)
            kind = rng.choice(6, 4, p=[0.49, 0.14, 0.08, 0.08, 0.13, 0.08])
            if i < 72:
                r *= 0.03
                yaw *= 0.05
                kind[:] = 0
            elif i % 4 == 0:
                kind[: i % 3 + 1] = 0
                kind[i % 3 + 1 :] = 4
            if i % 7 == 5:
                kind[:] = 0
            r[kind == 1] = rng.uniform(0.00215, 0.008, (kind == 1).sum())
            yaw[kind == 2] = rng.choice([-1, 1], (kind == 2).sum()) * rng.uniform(
                0.108, 3.14, (kind == 2).sum()
            )
            f[kind == 3] = (face + rng.integers(1, 6, (kind == 3).sum())) % 6
            xy = (
                center
                + np.array(CELL_CENTERS)
                + r[:, None] * np.stack([np.cos(angle), np.sin(angle)], 1)
            )
            xy[kind == 4] = np.array(
                [[0.10, 0.10], [0.104, -0.098], [0.296, 0.126], [0.296, -0.126]]
            )[kind == 4]
            if (kind == 5).any():
                a = int(np.argmax(kind == 5))
                b = (a + int(rng.integers(1, 4))) % 4
                xy[[a, b]] = xy[[b, a]]
                kind[kind == 5] = 0
                kind[[a, b]] = 5
            pose(s, xy, f, yaw)
            varied = i >= 72 and (i >= n or i % 3 == 1)
            rig.apply(sample(seed, i, "both" if varied else "clean"))
            raw = frame(s)
            grid = torch.tensor(
                grids(center).reshape(1, -1, 24, 2), dtype=torch.float32
            )
            if varied:
                code = adapt.encode(raw)
                rgb = adapt.correct(raw, code)
                codes.append(code)
            else:
                rgb = raw
            crop = (
                grid_sample(rgb, grid, align_corners=False)[0]
                .view(3, 4, 24, 24)
                .transpose(0, 1)
            )
            samples[i] = (crop * 255).round().byte()
            labels.append(np.stack([np.full(4, face), kind], 1))
            if (i + 1) % 500 == 0:
                print("render", i + 1, flush=True)
        torch.save((samples, torch.tensor(np.stack(labels)), n), DATA / "judge.pt")
    finally:
        s.close()


if __name__ == "__main__":
    generate()
