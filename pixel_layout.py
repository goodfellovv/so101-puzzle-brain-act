"""Continuous, reachable table distribution without an exclusion zone around the goal."""

import math

import mujoco
import numpy as np

from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from task import (
    CUBE_WIDTH,
    GOALS,
    SETUP_CLEARANCE,
    SETUP_SETTLE_TIME,
    on_table,
    table_height,
    upright,
)
from transfer_layout import disjoint

NAME = "pixel-v1"


def sample(seed, index):
    rng = np.random.default_rng([seed, index, 890])
    f = rng.integers(6, size=4)
    a = rng.uniform(-np.pi, np.pi, 4)
    half = 0.02 * (abs(np.cos(a)) + abs(np.sin(a)))
    for _ in range(4096):
        p = rng.uniform([0.0388353, -0.154], [0.319, 0.154], (4, 2))
        r = np.linalg.norm(p - [0.0388353, 0], axis=1)
        if (
            r.min() >= 0.096
            and r.max() <= 0.28
            and np.all(abs(p[:, 1] - 0.0018) + half <= 0.155)
            and disjoint(p, a)
        ):
            return p, f, a
    raise RuntimeError("Could not place cubes")


def set_cubes(s, p, f, a):
    height = table_height(s) + CUBE_WIDTH / 2 + SETUP_CLEARANCE
    for name, xy, face, yaw in zip(CUBES, p, f, a, strict=True):
        j = s.data.joint(name + "_free")
        j.qpos[:3] = [*xy, height]
        j.qvel[:] = 0
        n, r = FACE_NORMALS[face], FACE_RIGHT[face]
        c, t = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -t, 0], [t, c, 0], [0, 0, 1]]) @ np.stack(
            [r, np.cross(n, r), n]
        )
        mujoco.mju_mat2Quat(j.qpos[3:], rot.ravel())
    mujoco.mj_forward(s.model, s.data)


def layout(s, seed, index, fruit):
    s.reset("scatter_0", goal=GOALS[fruit] if fruit is not None else None)
    p, f, a = sample(seed, index)
    set_cubes(s, p, f, a)
    mujoco.mj_step(
        s.model, s.data, nstep=math.ceil(SETUP_SETTLE_TIME / s.model.opt.timestep)
    )
    mujoco.mj_forward(s.model, s.data)
    for name, face in zip(CUBES, f, strict=True):
        cube = s.data.body(name)
        if not (upright(cube, face) and on_table(s, cube)):
            raise ValueError(f"{name} did not settle on face {face}")
    return NAME
