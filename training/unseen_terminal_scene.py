"""Common-camera verification benchmark on random procedural artwork for U67."""

from pathlib import Path

import mujoco
import numpy as np

from pixel_layout import sample, set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from transfer_layout import disjoint

DATA = Path("outputs/unseen/cells67")
SEED = 44230668
PRINT = 907131
N = 1440


def scene(i, seed=SEED, limits=(5, 7, 9)):
    rng = np.random.default_rng([seed, i, 917])
    site = rng.uniform([0.188, -0.09], [0.245, 0.09])
    face = int(rng.integers(6))
    label = int(np.searchsorted(limits, i % 10, side="right"))
    which = int(rng.integers(4))
    faces = np.full(4, face)
    if label == 3:
        faces[which] = (face + rng.integers(1, 6)) % 6
    order = rng.permutation(4)
    for _ in range(5000):
        radius = rng.uniform(0, 0.00165, 4)
        angles = rng.uniform(-np.pi, np.pi, 4)
        yaw = rng.uniform(-0.035, 0.035, 4)
        if label == 1:
            radius[which] = rng.uniform(0.00201, 0.0038)
        if label == 2:
            yaw[which] = rng.choice([-1, 1]) * np.deg2rad(rng.uniform(5.1, 12.2))
        points = (
            site
            + np.asarray(CELL_CENTERS)
            + radius[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        )
        if disjoint(points, yaw):
            return site, face, label, order, points, faces, yaw
    raise ValueError(f"No valid final pose for {i}")


def render(dest=DATA, seed=SEED, base=PRINT, count=8, limits=(5, 7, 9)):
    from training.trio_sources import TrainingSim

    dest.mkdir(parents=True, exist_ok=True)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        for group in range(count):
            env.register(0, base + group)
            env.bind(np.arange(4))
            for begin in range(group * 180, (group + 1) * 180, 12):
                path = dest / f"views-{begin:04d}.npy"
                if path.exists():
                    continue
                batch = []
                for i in range(begin, begin + 12):
                    env.reset("scatter_0")
                    rig.vary(seed, i, shifted=True)
                    set_cubes(env, *sample(seed, i))
                    before = env.frames(["top"])["top"].copy()
                    set_cubes(env, *scene(i, seed, limits)[4:])
                    for name in CUBES:
                        env.data.joint(name + "_free").qpos[2] = 0.01994
                    mujoco.mj_forward(env.model, env.data)
                    after = env.frames(["top"])["top"].copy()
                    batch.append([before, after])
                np.save(path.with_suffix(".tmp.npy"), batch)
                path.with_suffix(".tmp.npy").rename(path)
                if (begin + 12) % 60 == 0:
                    print("rendered", begin + 12, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    render()
