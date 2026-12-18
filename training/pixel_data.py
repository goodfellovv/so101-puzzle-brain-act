"""Training only. RGB labels and calibration targets never go to the evaluator."""

from pathlib import Path

import mujoco
import numpy as np

from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CUBES

VIEWS = np.array(
    [
        [1.3, -0.6, -0.541889, 1.508208, -0.711993, 0.32],
        [0.2, -0.974390, -0.259652, 1.629739, -0.698045, 0.32],
    ]
)
ROOT = Path("data/pixel")


def collect(n=1600):
    ROOT.mkdir(exist_ok=True, parents=True)
    s = PixelSim()
    try:
        s.reset("scatter_0")
        q = []
        grids = []
        # Offline supervision for two spatial transformer lattices.
        yy, xx = np.mgrid[:160, :160]
        xyz = np.stack(
            [
                (xx + 10) * 0.002,
                (yy - 80) * 0.002,
                np.full_like(xx, 0.03994, dtype=float),
            ],
            -1,
        )
        for ctrl in VIEWS:
            for _ in range(45):
                s.step(ctrl, render=False)
            q.append(s.data.qpos[:6].copy())
            cam = s.data.camera("wrist")
            d = (xyz - cam.xpos) @ cam.xmat.reshape(3, 3)
            uv = d[:, :, :2] / -d[:, :, 2:] * np.sqrt(3) * [0.75, -1]
            grids.append(uv)
        np.savez(ROOT / "lattice.npz", grid=grids, q=q)
        rgb = np.lib.format.open_memmap(
            ROOT / "wrist.npy", "w+", np.uint8, (n, 2, 240, 320, 3)
        )
        labels = []
        rng = np.random.default_rng(9541)
        for i in range(n):
            pos, faces, yaw = sample(58071, i)
            s.reset("scatter_0")
            set_cubes(s, pos, faces, yaw)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            for j in range(2):
                s.data.qpos[:6] = q[j] + rng.normal(0, 0.00036, 6)
                mujoco.mj_forward(s.model, s.data)
                rgb[i, j] = s.frames(["wrist"])["wrist"]
            labels.append(np.c_[pos / 0.002 - [10, -80], faces, yaw])
            if (i + 1) % 200 == 0:
                np.save(ROOT / "labels.npy", labels)
                print("views", i + 1, flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    collect()
