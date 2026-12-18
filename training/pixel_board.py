"""Generate positive and counterfactual top observations. No test schedules."""

import mujoco
import numpy as np

from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CUBES
from task import cell_xy
from training.pixel_data import ROOT


def collect(n=1800):
    s = PixelSim()
    rng = np.random.default_rng(74401)
    try:
        s.reset("scatter_0")
        cxy = np.stack([cell_xy(s, j) for j in range(4)])
        cam = s.data.camera("top")

        def project(p):
            d = (p - cam.xpos[:2]) / (cam.xpos[2] - 0.03994)
            return d / np.tan(np.pi / 12) * [0.75, -1]

        yy, xx = np.mgrid[:160, :160]
        grid = project(np.stack([(xx + 10) * 0.002, (yy - 80) * 0.002], -1))
        v = np.arange(24) - 11.5
        boxes = project(cxy[:, None, None, :] + np.stack(np.meshgrid(v, v), -1) * 0.002)
        np.savez(ROOT / "top_grid.npz", grid=grid, boxes=boxes)
        frames = np.lib.format.open_memmap(
            ROOT / "board.npy", "w+", np.uint8, (n, 240, 320, 3)
        )
        labels = []
        for i in range(n):
            s.reset("scatter_0")
            p, f, a = sample(340673, i)
            target = rng.integers(6, size=4)
            np.arange(4)
            valid = np.zeros(4, dtype=bool)
            kind = np.zeros(4, dtype=int)
            if i % 6:
                kind = rng.choice([1, 2, 3, 4, 5], 4, p=[0.56, 0.12, 0.12, 0.12, 0.08])
                d = rng.uniform(-np.pi, np.pi, 4)
                size = rng.uniform(0, 0.00185, 4)
                size[kind == 2] = rng.uniform(0.0023, 0.007, (kind == 2).sum())
                p = cxy + size[:, None] * np.stack([np.cos(d), np.sin(d)], -1)
                f = target.copy()
                f[kind == 3] = (
                    target[kind == 3] + rng.integers(1, 6, (kind == 3).sum())
                ) % 6
                a = rng.uniform(-0.077, 0.077, 4)
                a[kind == 4] = rng.choice([-1, 1], (kind == 4).sum()) * rng.uniform(
                    0.105, np.pi, (kind == 4).sum()
                )
                p[kind == 5] = [0.13, -0.11]
                valid = kind == 1
                if i % 11 == 1:
                    # Include wrong identities showing the requested fruit.
                    p = p[::-1]
                    f = target[::-1]
                    a = a[::-1]
                    kind[:] = 6
                    valid[:] = False
            set_cubes(s, p, f, a)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            if i % 5 == 1:
                s.data.qpos[:6] = rng.uniform(
                    [-0.91, -0.8, -0.25, 1.12, -1.7, 0.1],
                    [0.85, 0.1, 0.6, 1.58, 1.6, 0.6],
                )
            mujoco.mj_forward(s.model, s.data)
            frames[i] = s.frames(["top"])["top"]
            labels.append(np.stack([target, valid, kind], 1))
            if i % 300 == 299:
                print(i + 1, flush=True)
        np.save(ROOT / "board_label.npy", labels)
    finally:
        s.close()


if __name__ == "__main__":
    collect()
