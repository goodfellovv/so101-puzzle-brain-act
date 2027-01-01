"""Development only. Test wrist recognition with zero to three completed cells."""

from pathlib import Path

import mujoco
import numpy as np

from pixel_layout import sample, set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from transfer_layout import disjoint
from trio_scene import TrioSim

DEST = Path("outputs/unseen/neighbors31")
SEED = 31879842


def scene(env, i):
    rng = np.random.default_rng([SEED, i, 56])
    n = i % 4
    ids = rng.permutation(4) + (i // 4 % 3) * 4
    env.bind(ids)
    env.reset("scatter_0")
    center = rng.uniform([0.188, -0.086], [0.220, 0.086])
    goal = int(rng.integers(6))
    for j in range(500):
        p, face, yaw = sample(SEED, i + j * 1000)
        if n:
            corners = np.array(CELL_CENTERS)[ids[:n] % 4]
            p[:n] = center + corners + np.sign(corners) * 0.00055
            yaw[:n] = rng.normal(0, 0.009, n)
            face[:n] = goal
        if disjoint(p, yaw):
            break
    else:
        raise RuntimeError(i)
    set_cubes(env, p, face, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    return np.column_stack([p, face, yaw, ids, np.arange(4) < n])


def render():
    DEST.mkdir(exist_ok=False, parents=True)
    env = TrioSim()
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    labels = []
    try:
        rig = RandomMount(env)
        for start in range(0, 384, 32):
            block = []
            for i in range(start, start + 32):
                labels.append(scene(env, i))
                rig.vary(SEED, i, shifted=True)
                views = []
                for q in poses:
                    env.data.qpos[:6] = q
                    mujoco.mj_forward(env.model, env.data)
                    views.append(env.frames(["wrist"])["wrist"].copy())
                block.append(views)
            np.save(DEST / f"views-{start:03}.npy", np.asarray(block))
            print(len(labels), "wrist samples", flush=True)
        np.save(DEST / "labels.npy", labels)
    finally:
        env.close()


if __name__ == "__main__":
    render()
