"""Measure end-effector delivery and release drift. Development episodes only."""

import numpy as np


def trace(version, index):
    with np.load(f"outputs/float/{version}/{index:02}.npz") as f:
        token = f["latent"][:, 0].astype(int)
        pos = f["qpos"][:, 6:].reshape(-1, 4, 7)[:, :, :3] * 1000
        center = f["site"][0] * 1000
    ticks = [74, 84, 92, 96, 101, 125]
    print(version, index, "site", center.round(1), "ticks", ticks)
    for k in np.flatnonzero(
        (token >= 22) & (token < 58) & (np.roll(token, 1) != token)
    ):
        code = token[k] - 22
        c = code // 9
        target = center + np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])[c] * 20.5
        d = pos[k + np.array(ticks), c].copy()
        d[:, :2] -= target
        print(
            code,
            k,
            np.round(d, 2).tolist(),
            "final",
            (pos[-1, c, :2] - target).round(2),
        )


if __name__ == "__main__":
    for version in ("f11", "f13"):
        for index in (6, 7):
            trace(version, index)
