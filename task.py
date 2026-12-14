"""Initial conditions and scoring. No model code."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from preview import fruit_goals
from sim import (
    CELL_CENTERS,
    CUBES,
    FACE_NORMALS,
    FACE_RIGHT,
    JOINTS,
    KEYFRAMES,
    MIN_NORMAL_Z,
    POSITION_TOLERANCE,
    ROUNDING_TOLERANCE,
    YAW_TOLERANCE,
)

COMMANDS = {
    "клубника": "Собери клубнику.",
    "яблоко": "Собери яблоко.",
    "вишня": "Собери вишню.",
    "банан": "Собери банан.",
    "груша": "Собери грушу.",
    "виноград": "Собери виноград.",
}
GOALS = fruit_goals()


def layout(sim, seed, index, fruit):
    """Same distribution as so101-puzzle/act_pipeline/fruit.py at 5d84512."""
    rng = np.random.default_rng([seed, index])
    key = KEYFRAMES[int(rng.integers(len(KEYFRAMES)))]
    reset_scatter(sim, key, rng, goal=GOALS[fruit])
    for body in CUBES:
        face = int(rng.integers(6))
        yaw = rng.integers(4) * math.pi / 2 + rng.uniform(-0.14, 0.14)
        if not prepare_cube(sim, sim.data.body(body), face, yaw):
            raise RuntimeError(f"Obstructed layout {seed}/{index}")
    return key


# Layout and scoring geometry from so101-puzzle 5d84512.
CUBE_WIDTH = 0.040
XY_JITTER = 0.008
YAW_JITTER = math.radians(8)
SETUP_CLEARANCE = 0.001
SETUP_SETTLE_TIME = 0.3


def yaw_of(axis):
    return math.atan2(axis[1], axis[0])


def yaw_error(actual, expected):
    return abs(math.remainder(actual - expected, math.tau))


def face_yaw(cube, face):
    return yaw_of(cube.xmat.reshape(3, 3) @ FACE_RIGHT[face])


def top_face(cube):
    return int(np.argmax(FACE_NORMALS @ cube.xmat.reshape(3, 3)[2]))


def upright(cube, face):
    normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[face]
    return top_face(cube) == face and normal_z >= MIN_NORMAL_Z - ROUNDING_TOLERANCE


def table_height(sim):
    return sim.data.geom("table").xpos[2] + sim.model.geom("table").size[2]


def on_table(sim, cube):
    table = sim.model.geom("table")
    pose = sim.data.geom(table.id)
    center_local = pose.xmat.reshape(3, 3).T @ (cube.xpos - pose.xpos)
    if np.any(np.abs(center_local[:2]) > table.size[:2]):
        return False
    support = {table.id, sim.model.geom(f"{cube.name}_collision").id}
    return any(set(contact.geom) == support for contact in sim.data.contact)


def prepare_cube(sim, cube, face, yaw):
    """Set one freejoint before the episode and wait for an untouched landing."""
    normal, right = FACE_NORMALS[face], FACE_RIGHT[face]
    # Express the cube in the selected face's right, up and normal axes.
    face_basis = np.stack((right, np.cross(normal, right), normal))
    c, s = math.cos(yaw), math.sin(yaw)
    world_basis = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    rotation = world_basis @ face_basis
    model, data = sim.model, sim.data
    joint = data.joint(f"{cube.name}_free")
    joint.qpos[2] = table_height(sim) + CUBE_WIDTH / 2 + SETUP_CLEARANCE
    mujoco.mju_mat2Quat(joint.qpos[3:], rotation.ravel())
    joint.qvel[:] = 0
    mujoco.mj_forward(model, data)

    arm_root = model.body("base").id
    geom_roots = model.body_rootid[model.geom_bodyid]
    for _ in range(math.ceil(SETUP_SETTLE_TIME / model.opt.timestep)):
        mujoco.mj_step(model, data)
        roots = geom_roots[data.contact.geom]
        if np.any(np.any(roots == arm_root, axis=1) & np.any(roots == cube.id, axis=1)):
            return False
    mujoco.mj_forward(model, data)
    return upright(cube, face) and on_table(sim, cube)


def reset_scatter(sim, keyframe, rng, *, goal=None):
    """Reset and perturb all four cubes before preparing a skill's target cube."""
    sim.reset(keyframe, goal=goal)
    for name in CUBES:
        joint = sim.data.joint(f"{name}_free")
        joint.qpos[:2] += rng.uniform(-XY_JITTER, XY_JITTER, size=2)
        half_angle = rng.uniform(-YAW_JITTER, YAW_JITTER) / 2
        offset = np.array((math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)))
        mujoco.mju_mulQuat(joint.qpos[3:], offset, joint.qpos[3:].copy())
    mujoco.mj_forward(sim.model, sim.data)


@dataclass(frozen=True)
class Goal:
    cube: int
    face: int
    yaw: float
    cell: int


def cell_xy(sim, cell):
    area = sim.data.body("assembly_area")
    return area.xpos[:2] + area.xmat.reshape(3, 3)[:2, :2] @ CELL_CENTERS[cell]


def score(sim, goal):
    cube = sim.data.body(CUBES[goal.cube])
    distance = float(np.linalg.norm(cube.xpos[:2] - cell_xy(sim, goal.cell)))
    error = yaw_error(face_yaw(cube, goal.face), goal.yaw)
    normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[goal.face]
    return {
        "success": bool(
            distance <= POSITION_TOLERANCE
            and error <= YAW_TOLERANCE
            and upright(cube, goal.face)
            and on_table(sim, cube)
        ),
        "face_up": top_face(cube),
        "center_error_mm": 1000 * distance,
        "yaw_error_deg": math.degrees(error),
        "tilt_deg": math.degrees(math.acos(float(np.clip(normal_z, -1, 1)))),
        "supported": on_table(sim, cube),
        "home_error_rad": float(
            np.max(np.abs(sim.data.qpos[: len(JOINTS)] - sim.model.key(0).qpos[: len(JOINTS)]))
        ),
    }
