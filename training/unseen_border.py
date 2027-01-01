"""Diagnostic wrist views after independent disturbances at the edge of the workspace."""

from pathlib import Path

import mujoco
import numpy as np

from pixel_layout import sample, set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from transfer_layout import disjoint
from trio_scene import TrioSim

DEST = Path("outputs/unseen/border54")
SEED = 7317524
TRAIN = DEST.with_name("border55")
TRAIN_SEED = 6927315


def scene(env, i, seed=SEED):
    rng = np.random.default_rng([seed, i, 438])
    n = i % 4
    ids = rng.permutation(4) + (i // 4 % 3) * 4
    env.bind(ids)
    env.reset("scatter_0")
    center = rng.uniform([0.188, -0.086], [0.220, 0.086])
    goal = int(rng.integers(6))
    for j in range(1000):
        p, face, yaw = sample(seed, i + j * 10000)
        if p[:, 0].min() > (0.067 if seed == SEED else 0.052):
            continue
        priority = np.argsort(p[:, 0])
        ix = np.r_[rng.permutation(priority[1:]), priority[0]]
        p, face, yaw = p[ix], face[ix], yaw[ix]
        delta = rng.uniform(-0.012, 0.012, 2)
        p[-1] += delta
        if n:
            corners = np.asarray(CELL_CENTERS)[ids[:n] % 4]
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
    return np.column_stack(
        [p, face, yaw, ids, np.arange(4) < n, np.tile(center, (4, 1))]
    )


def render(dest=DEST, count=288, seed=SEED):
    dest.mkdir(exist_ok=True, parents=True)
    env = TrioSim()
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    labels = []
    try:
        rig = RandomMount(env)
        for start in range(0, count, 16):
            path = dest / f"views-{start:03}.npy"
            block = []
            for i in range(start, start + 16):
                labels.append(scene(env, i, seed))
                if path.exists():
                    continue
                rig.vary(seed, i, shifted=True, train=seed != SEED)
                views = []
                for q in poses:
                    env.data.qpos[:6] = q
                    mujoco.mj_forward(env.model, env.data)
                    views.append(env.frames(["wrist"])["wrist"].copy())
                block.append(views)
            if block:
                np.save(path.with_suffix(".tmp.npy"), np.asarray(block))
                path.with_suffix(".tmp.npy").rename(path)
            print(len(labels), "wrist samples", flush=True)
        np.save(dest / "labels.npy", labels)
    finally:
        env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    if parser.parse_args().train:
        render(TRAIN, 576, TRAIN_SEED)
    else:
        render()
