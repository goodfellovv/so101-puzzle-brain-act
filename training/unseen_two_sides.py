"""Full, isolated correction demonstrations from an ordinary wrist observation."""

from pathlib import Path

import mujoco
import numpy as np

from floating_scene import remove_tape
from sim import CUBES, Sim
from training.unseen_finger import alternate
from training.unseen_press import OFFSETS, measure, place, scenario

DATA = Path("data/unseen")
ATT = np.load("data/closed/attention.npy", mmap_mode="r")
START, END = ATT[752, 7:13].copy(), ATT[-1, 1:7].copy()


def example(seed, i):
    c, _, site, p, f, yaws = scenario(seed, i)
    rng = np.random.default_rng([seed, i, 6828])
    for _ in range(100):
        delta = rng.uniform(0, 0.0055, 2)
        if np.linalg.norm(delta) > 0.0021:
            break
    p[c] = site + OFFSETS[c] + np.sign(OFFSETS[c]) * delta
    yaws[c] = np.deg2rad(rng.uniform(-1.3, 1.3))
    return c, site, p, f, yaws


def blend(a, b, n):
    t = np.linspace(0, 1, n + 1)[1:, None]
    return a + (b - a) * t * t * (3 - 2 * t)


def demonstration(env, site, c, *, transverse=False):
    x = alternate(env, site, c, int(transverse))
    y = alternate(env, site, c, int(not transverse))
    if x is None or y is None:
        return None
    return np.vstack(
        [
            blend(START, x[0], 52),
            x,
            blend(x[-1], y[0], 48),
            y,
            blend(y[-1], END, 70),
            np.tile(END, (8, 1)),
        ]
    )


def rollout(env, case, teacher=demonstration):
    c, site, p, face, yaws = case
    env.reset("scatter_0")
    u = teacher(env, site, c)
    if u is None:
        return [c, 0, 0, 0, 0, 0, np.nan, np.nan, np.nan]
    place(env, p, face, yaws, START)
    arm = env.model.body("base").id
    boxes = {env.model.body(k).id for k in CUBES}
    roots = env.model.body_rootid[env.model.geom_bodyid]
    early = False
    for j, command in enumerate(u):
        env.step(command, render=False, telemetry=False)
        if j < 52:
            early |= any(
                (a == arm and b in boxes) or (b == arm and a in boxes)
                for a, b in (roots[x.geom] for x in env.data.contact)
            )
    for _ in range(14):
        env.advance(telemetry=False)
    mujoco.mj_forward(env.model, env.data)
    state, errors = measure(env, site, face)
    tip = env.data.site("gripperframe").xpos
    home = (
        np.abs(env.data.qpos[:6] - END).max() < 0.02
        and tip[2] >= 0.09
        and np.linalg.norm(tip[:2] - site) >= 0.1
    )
    ok = home and state.all() and not early
    return [
        c,
        1,
        int(ok),
        int(not np.delete(state, c).all()),
        int(early),
        int(home),
        *errors[c],
    ]


def stats(records):
    a = np.array(records)
    print("by corner, reach, correct, other damage, early contact, return")
    for j in range(4):
        print(j, a[a[:, 0] == j, 1:6].sum(0).astype(int))
    print("total", len(a), a[:, 1:6].sum(0).astype(int), flush=True)
    return a


def run():
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        for i in range(80):
            records.append(rollout(env, example(8128437, i)))
            if (i + 1) % 16 == 0:
                print(i + 1, flush=True)
    finally:
        env.close()
    out = stats(records)
    np.save(DATA / "u159.npy", out)
    print(
        "passed", out[:, 2].sum() >= 68 and out[:, 3].sum() <= 1 and not out[:, 4].sum()
    )


if __name__ == "__main__":
    run()
