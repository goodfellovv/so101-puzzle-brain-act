"""Measure registration bias on the same recorded development states in two renderers."""

from pathlib import Path

import mujoco
import numpy as np

from brain_act.mount import balance, correct, features, transform
from sim import CUBES, Sim
from transfer_layout import configure


def compare():
    folder = Path("runs/transfer-S17")
    scale = np.array([1544.0, -1544.0])
    errors = {}
    for mode in ("light", "full"):
        sim = Sim(light_render=mode == "light")
        try:
            for index in range(12):
                sim.reset("scatter_0")
                configure(sim, 918031, index)
                with np.load(folder / f"{index:02}.npz") as f:
                    sim.data.qpos[:] = f["qpos"][32]
                mujoco.mj_forward(sim.model, sim.data)
                top = sim.frames(["top"])["top"]
                x = features(correct(top, balance(top)))
                camera = sim.model.camera("top")
                yaw = 2 * np.arctan2(camera.quat[3], camera.quat[0])
                truth = np.r_[camera.pos[:2] - [0.20375, 0.00180], yaw]
                # Measured 3D centre of the top surface, projected into the actual camera.
                q = sim.data.camera("top")
                points = np.stack([sim.data.body(n).xpos.copy() for n in CUBES])
                points[:, 2] += 0.02
                view = (points - q.xpos) @ q.xmat.reshape(3, 3)
                fpx = 240 / np.tan(np.deg2rad(float(camera.fovy[0])) / 2)
                pixels = [319.5, 239.5] + fpx * view[:, :2] * [1, -1] / (-view[:, 2:])
                ones = np.c_[pixels, np.ones(len(pixels))]
                for key in ("S02", "S05"):
                    with np.load(f"checkpoints/{key}.npz") as reg:
                        pred = x @ reg["w"] + reg["b"]
                    shift = ones @ (transform(pred, scale) - transform(truth, scale)).T
                    errors.setdefault((mode, key), []).extend(
                        np.linalg.norm(shift / scale, axis=1) * 1000
                    )
        finally:
            sim.close()
    for (mode, key), values in errors.items():
        print(
            mode,
            key,
            len(values),
            "errors in mm p50/p95/max",
            np.percentile(values, [50, 95, 100]),
        )
        print("within 1 mm", int((np.array(values) <= 1).sum()), "/48")


if __name__ == "__main__":
    compare()
