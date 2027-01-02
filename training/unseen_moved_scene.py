"""Test fixture for one known disturbance. No policy imports."""

import mujoco
import numpy as np

from pixel_layout import set_cubes
from sim import CELL_CENTERS, CUBES

SEED, FIRST = 32679815, 386742


def change_scene(env, i, selected, site, face):
    rng = np.random.default_rng([SEED, i, 61927])
    delta = rng.uniform(-0.00045, 0.00045, (4, 2))
    theta = rng.uniform(0, np.pi / 2)
    delta[selected] = (
        np.sign(CELL_CENTERS[selected])
        * rng.uniform(0.0021, 0.006)
        * np.array([np.cos(theta), np.sin(theta)])
    )
    yaw = np.deg2rad(rng.uniform(-0.6, 0.6, 4))
    yaw[selected] = np.deg2rad(rng.uniform(-1.3, 1.3))
    set_cubes(env, site + CELL_CENTERS + delta, [face] * 4, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    return delta
