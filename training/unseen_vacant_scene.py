"""Isolated test fixtures for a far-away piece. No Torch dependency."""

import numpy as np

from pixel_layout import sample
from sim import CELL_CENTERS
from training.unseen_two_sides import example


def vacant(seed, i):
    c, site, p, f, yaw = example(seed, i)
    rng = np.random.default_rng([seed, i, 68307])
    faces = np.full(4, f)
    missing = (i // 4) % 2
    if missing:
        faces[c] = (int(f) + int(rng.integers(1, 6))) % 6
    target = site + np.asarray(CELL_CENTERS[c])
    for j in range(50):
        pos, _, rot = sample(seed, i * 50 + j)
        valid = (np.linalg.norm(pos - target, axis=-1) >= 0.085) & (
            np.linalg.norm(pos[:, None] - np.delete(p, c, axis=0), axis=-1).min(-1)
            > 0.065
        )
        if valid.any():
            a = int(valid.argmax())
            p[c], yaw[c] = pos[a], rot[a]
            return np.arange(4), site, p, faces, yaw, f, c, missing
    raise AssertionError("Could not place fourth part")
