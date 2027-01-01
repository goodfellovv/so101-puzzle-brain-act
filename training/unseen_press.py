"""Feasibility of a different correction skill in demonstration physics only."""

import mujoco
import numpy as np

from expert.kinematics import OPEN, solve_ik
from floating_scene import remove_tape
from pixel_layout import set_cubes
from sim import CELL_CENTERS, CUBES, Sim
from task import face_yaw, on_table, upright, yaw_error

OFFSETS = np.asarray(CELL_CENTERS)


def scenario(seed, i):
    c, axis = i % 4, i // 4 % 2
    sign = np.sign(OFFSETS[c, axis])
    rng = np.random.default_rng([seed, i, 1781])
    site = rng.uniform([0.188, -0.086], [0.220, 0.086])
    positions = site + OFFSETS + rng.uniform(-0.00045, 0.00045, (4, 2))
    positions[c, axis] = (
        site[axis] + OFFSETS[c, axis] + sign * rng.uniform(0.0025, 0.006)
    )
    yaws = np.deg2rad(rng.uniform(-0.6, 0.6, 4))
    return c, axis, site, positions, rng.integers(6), yaws


def target(site, c, axis):
    sign = np.sign(OFFSETS[c, axis])
    direction = np.eye(2)[axis] * sign
    # The moving jaw stays open. Use the other surface of the rigid finger
    # for the far side to keep roll inside the demonstration robot limits.
    reverse = axis == 0 and sign > 0
    yaw = 0.0 if not axis else -sign * np.pi / 2
    center = site + OFFSETS[c]
    point = center + direction * (0.020 + (0.024 if reverse else -0.0194))
    return direction, point, yaw


def demonstration(env, site, c, axis, *, back=False):
    outward, point, yaw = target(site, c, axis)
    q = env.data.qpos[:6].copy()
    out = []
    initial = point + outward * 0.012
    if back and outward[0] > 0:
        point = point + 0.007 * outward
        initial = point + 0.009 * outward
    for p, z, n in [
        (initial, 0.051, 1),
        (initial, 0.021, 13),
        (point, 0.021, 18),
        (point, 0.021, 3),
        (initial, 0.021, 14),
        (initial, 0.051, 12),
    ]:
        x = solve_ik(env.model, env.data, np.r_[p, z], yaw, OPEN, q)
        if x is None:
            return None
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.extend(q + (x - q) * (3 - 2 * t) * t * t)
        q = x
    return np.stack(out)


def place(env, p, face, yaws, q):
    env.reset("scatter_0")
    set_cubes(env, p, [face] * 4, yaws)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    env.data.qpos[:6] = q
    env.data.ctrl[env._actuators] = q
    mujoco.mj_forward(env.model, env.data)


def measure(env, site, face):
    status = []
    distances = []
    for j, k in enumerate(CUBES):
        body = env.data.body(k)
        delta = 1000 * (body.xpos[:2] - site - OFFSETS[j])
        yaw = np.rad2deg(yaw_error(face_yaw(body, face), 0.0))
        ok = (
            on_table(env, body)
            and upright(body, face)
            and np.linalg.norm(delta) <= 2
            and yaw <= 5
        )
        status.append(ok)
        distances.append([*delta, yaw])
    return np.asarray(status), np.asarray(distances)


def test(env, case, teacher=demonstration):
    c, axis, site, p, face, yaws = case
    env.reset("scatter_0")
    u = teacher(env, site, c, axis)
    if u is None:
        return [c, axis, 0, 0, 0, np.nan, np.nan, np.nan]
    place(env, p, face, yaws, u[0])
    for command in u:
        env.step(command, render=False, telemetry=False)
    for _ in range(12):
        env.advance(telemetry=False)
    status, errors = measure(env, site, face)
    sign = np.sign(OFFSETS[c, axis])
    return [
        c,
        axis,
        1,
        int(status.all()),
        int(not np.delete(status, c).all()),
        sign * errors[c, axis],
        errors[c, 1 - axis],
        errors[c, 2],
    ]


def summary(values):
    for j in range(2):
        for k in range(2):
            mask = (values[:, 1] == j) & (
                (OFFSETS[values[:, 0].astype(int), j] > 0) == k
            )
            a = values[mask]
            valid = a[a[:, 2] > 0, 5:]
            print(
                "axis",
                j,
                k,
                len(a),
                "reachable hit damaged",
                a[:, 2:5].sum(0).astype(int),
                "median mm deg",
                np.median(valid, axis=0).round(3) if len(valid) else None,
            )
    a, b, c = values[:, 2:5].sum(0).astype(int)
    print("total", len(values), a, b, c, "passed", b >= 60 and c <= 2, flush=True)


def run():
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    try:
        cases = [scenario(81843559, i) for i in range(96)]
        records = np.array([test(env, case) for case in cases])
        for i in range(8):
            np.testing.assert_array_equal(records[i], test(env, cases[i]))
        summary(records)
    finally:
        env.close()


if __name__ == "__main__":
    run()
