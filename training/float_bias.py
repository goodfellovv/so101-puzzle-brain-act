"""Offline estimate of the grip errors of a frozen development policy."""

import mujoco
import numpy as np

from sim import CUBES, Sim
from training.float_teacher import demos


def diagnose(s, index):
    with np.load(f"outputs/float/f13/{index:02}.npz") as f:
        token = f["latent"][:, 0].astype(int)
        pos, raw = f["qpos"], f["raw"]
    versions = demos()
    for k in np.flatnonzero(
        (token >= 22) & (token < 58) & (np.roll(token, 1) != token)
    ):
        code = token[k] - 22
        c = code // 9
        s.data.qpos[:] = pos[k]
        mujoco.mj_forward(s.model, s.data)
        cube = s.data.body(CUBES[c])
        jaw = s.data.site("gripperframe")
        offset = (cube.xpos - jaw.xpos) @ jaw.xmat.reshape(3, 3) * 1000
        base, gain = versions[code, :, :42, :5]
        actual = raw[k : k + 42, :5]
        estimate = np.sum(gain * (actual - base)) / np.sum(gain**2)
        print(
            index,
            code,
            "held",
            offset.round(3),
            "signal",
            round(estimate, 3),
            "error mm",
            round(estimate - offset[1], 3),
            "fit residual rad",
            np.max(abs(actual - base - estimate * gain)).round(7),
        )


if __name__ == "__main__":
    s = Sim(render=False, light_render=True)
    for i in [6, 7]:
        diagnose(s, i)
    s.close()
