"""Estimate grasp priors on DAgger samples and export a fixed camera calibration."""

import numpy as np

from training.rollin import diagnostics, set_state


def calibrate(s):
    values = [[] for _ in range(19)]
    for i in [0, 8]:
        f = np.load(f"data/D04{i}.npz")
        for (m, a, b), state in zip(f["meta"], f["states"]):
            set_state(s, state)
            d, r, _, _ = diagnostics(s, m % 4)
            last = b if b != 9 else a
            values[m if last == 9 else last + 17].append(np.r_[d, r[:2, 2], r[1, 0]])
    site = s.data.site("gripperframe")
    camera = s.data.cam("wrist")
    basis = site.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
    trans = (camera.xpos - site.xpos) @ basis * 1000
    rotation = camera.xmat.reshape(3, 3).T @ basis
    f = 240 / np.tan(np.deg2rad(s.model.cam("wrist").fovy[0] / 2))
    K = np.array([[-f, 0.0, 319.5], [0.0, f, 239.5], [0.0, 0.0, 1.0]])
    projection = K @ np.c_[rotation, -rotation @ trans]
    return {
        "priors": np.array([np.mean(v, 0) for v in values]),
        "wrist_projection": projection,
    }
