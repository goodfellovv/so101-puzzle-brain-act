"""Diagnostic FK for comparing demonstration and prediction in development only."""

import mujoco
import numpy as np

from sim import Sim
from training.float_calibration import features
from training.float_teacher import Demonstrations, demos


def measure(s, solver, index):
    with np.load(f"outputs/float/f13/{index:02}.npz") as f:
        token = f["latent"][:, 0].astype(int)
        site, raw = f["site"][:1], f["raw"]
    versions = demos()
    coef = np.load("data/float/revised.npy")

    def xyz(q):
        s.data.qpos[:6] = q
        mujoco.mj_forward(s.model, s.data)
        return s.data.site("gripperframe").xpos.copy()

    for k in np.flatnonzero(
        (token >= 22) & (token < 58) & (np.roll(token, 1) != token)
    ):
        code = token[k] - 22
        base, gain = versions[code, :, :42, :5]
        actual = raw[k : k + 42, :5]
        estimate = np.sum(gain * (actual - base)) / np.sum(gain**2)
        dest = site + (features(site, np.array([estimate])) @ coef[code]) / 1000
        target = solver.targets(
            (versions[code, 0] + versions[code, 1] * estimate)[None], dest
        )[0, 90]
        actual = raw[k + 90]
        print(
            index,
            code,
            "delta milliradians",
            ((actual - target) * 1000).round(2),
            "mm",
            ((xyz(actual) - xyz(target)) * 1000).round(3),
        )


if __name__ == "__main__":
    s = Sim(render=False, light_render=True)
    solver = Demonstrations()
    for i in [6, 7]:
        measure(s, solver, i)
    s.close()
