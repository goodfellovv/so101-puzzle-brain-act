"""Simulation-only transfer distribution with no reserved work or drop areas."""

import itertools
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

NAME = "tabletop-v1"


def configure(s, seed, index, group="mixed"):
    """Express the camera position in the fixed horizontal frame of the robot."""
    m = s.model
    rng = np.random.default_rng([seed, index, 71])
    camera = m.camera("top")
    camera.pos[:] = [0.20375, 0.0018, 0.62]
    camera.quat[:] = [1, 0, 0, 0]
    if group in ("mount", "mixed"):
        # Translation and yaw of the camera relative to the arm.
        camera.pos[:2] += rng.choice([-1, 1], 2) * rng.uniform(0.006, 0.014, 2)
        yaw = rng.choice([-1, 1]) * rng.uniform(0.01, 0.055)
        camera.quat[:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    rng = np.random.default_rng([seed, index, 72])
    gain = np.ones(3)
    if group in ("light", "mixed"):
        gain = rng.uniform(0.85, 1.15, 3) * rng.uniform(0.53, 1.21)
    m.light_diffuse[:] = np.array([0.20, 0.19, 0.11, 0.085])[:, None] * gain
    m.vis.headlight.ambient[:] = 0.42 * gain
    m.vis.headlight.diffuse[:] = 0.16 * gain
    m.mat_rgba[m.material("blue_tape").id] = (
        m.material("table").rgba if group == "mixed" else [0.035, 0.24, 0.78, 1]
    )
    rng = np.random.default_rng([seed, index, 73])
    if group in ("joints", "mixed"):
        q = s.data.qpos[:6]
        q[:5] += rng.uniform(
            [-0.56, -0.21, -0.19, -0.25, -0.65], [0.24, 0.21, 0.19, 0.25, 0.65]
        )
        q[5] = rng.uniform(0.02, 0.45)
        s.data.ctrl[s._actuators] = q


def disjoint(centers, yaw):
    """Separating-axis check on the actual 40 mm square footprints."""
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.stack([np.column_stack([c, s]), np.column_stack([-s, c])], axis=1)
    for i, j in itertools.combinations(range(4), 2):
        test = np.vstack([axes[i], axes[j]])
        separation = abs(test @ (centers[j] - centers[i]))
        widths = (
            (abs(test @ axes[i].T).sum(1) + abs(test @ axes[j].T).sum(1))
            * CUBE_WIDTH
            / 2
        )
        if not (separation >= widths).any():
            return False
    return True


def sample(seed, index):
    rng = np.random.default_rng([seed, index, 87])
    faces = rng.integers(0, 6, 4)
    yaw = rng.uniform(-np.pi, np.pi, 4)
    for _ in range(1024):
        centers = rng.uniform([0.102, -0.125], [0.32, 0.125], size=(4, 2))
        r = np.linalg.norm(centers - [0.0388353, 0], axis=1)
        if r.min() >= 0.096 and r.max() <= 0.28 and disjoint(centers, yaw):
            return centers, faces, yaw
    raise RuntimeError("Unable to sample non-intersecting boxes")


def layout(s, seed, index, fruit):
    s.reset("scatter_0", goal=GOALS[fruit])
    configure(s, seed, index)
    centers, faces, yaw = sample(seed, index)
    height = table_height(s) + CUBE_WIDTH / 2 + SETUP_CLEARANCE
    for name, p, face, a in zip(CUBES, centers, faces, yaw, strict=True):
        j = s.data.joint(name + "_free")
        j.qpos[:3] = [*p, height]
        j.qvel[:] = 0
        n, r = FACE_NORMALS[face], FACE_RIGHT[face]
        c, t = np.cos(a), np.sin(a)
        R = np.array([[c, -t, 0], [t, c, 0], [0, 0, 1]]) @ np.stack(
            [r, np.cross(n, r), n]
        )
        mujoco.mju_mat2Quat(j.qpos[3:], R.ravel())
    mujoco.mj_forward(s.model, s.data)
    mujoco.mj_step(
        s.model, s.data, nstep=math.ceil(SETUP_SETTLE_TIME / s.model.opt.timestep)
    )
    mujoco.mj_forward(s.model, s.data)
    for name, face in zip(CUBES, faces, strict=True):
        cube = s.data.body(name)
        if not (upright(cube, face) and on_table(s, cube)):
            raise ValueError(f"{name} did not settle on face {face}")
    return NAME
