"""Continuous tabletop placements for a separate, explicitly named benchmark."""

import mujoco
import numpy as np

from sim import CUBES
from task import GOALS, prepare_cube

NAME = "free-v1"


def positions(rng):
    # Fully visible top surface, reachable grasp annulus, clearance from the
    # parked arm, assembly square, regrasp station and the other three boxes.
    for _ in range(64):
        pool = rng.uniform([0.102, -0.125], [0.32, 0.125], size=(1024, 2))
        r = np.linalg.norm(pool - [0.0388353, 0], axis=1)
        valid = (
            (r >= 0.096)
            & (r <= 0.280)
            & ((pool[:, 0] <= 0.157) | (np.abs(pool[:, 1]) >= 0.082))
        )
        pts = pool[valid]
        groups = pts[: len(pts) // 4 * 4].reshape(-1, 4, 2)
        d = np.linalg.norm(groups[:, :, None] - groups[:, None, :], axis=3)
        ok = np.flatnonzero((d + np.eye(4)).min((1, 2)) >= 0.073)
        if ok.size:
            return groups[ok[0]]
    raise RuntimeError("Could not sample separated cube centers")


def layout(s, seed, index, fruit):
    rng = np.random.default_rng([seed, index, 8031])
    s.reset("scatter_0", goal=GOALS[fruit])
    points = positions(rng)
    for name, p in zip(CUBES, points, strict=True):
        j = s.data.joint(name + "_free")
        j.qpos[:2] = p
        j.qpos[3:] = [1, 0, 0, 0]
        j.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)
    for name in CUBES:
        f = int(rng.integers(6))
        yaw = rng.uniform(-np.pi, np.pi)
        if not prepare_cube(s, s.data.body(name), f, yaw):
            raise RuntimeError(f"Obstructed {NAME} setup at {index}")
    return NAME
