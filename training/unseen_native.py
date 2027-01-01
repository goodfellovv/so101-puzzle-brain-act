"""Fresh placement-only known-art probe. Render without loading neural weights."""

from pathlib import Path

import numpy as np

from pixel_layout import set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from trio_scene import TrioSim

NATIVE = Path("outputs/unseen/cells75-native")
SEED = 78135689


def layout(i):
    # Same law as training.placement_data.sample, different independent draws.
    rng = np.random.default_rng([SEED, i])
    kit, face = divmod(i % 18, 6)
    site = rng.uniform([0.188, -0.09], [0.245, 0.09])
    state = rng.choice(5, 4, p=[0.13, 0.31, 0.29, 0.13, 0.14])
    radius = rng.uniform(0, 0.00115, 4)
    for code, lo, hi in ((1, 0.00115, 0.002), (2, 0.002, 0.004)):
        radius[state == code] = rng.uniform(lo, hi, (state == code).sum())
    yaw = rng.uniform(-0.070, 0.070, 4)
    k = (state == 3).sum()
    yaw[state == 3] = rng.choice([-1, 1], k) * np.deg2rad(rng.uniform(5.01, 24, k))
    angle = rng.uniform(-np.pi, np.pi, 4)
    points = (
        site
        + np.asarray(CELL_CENTERS)
        + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    )
    points[state == 4] = [0.45, 0.32]
    order = rng.permutation(4)
    return site, state, order + kit * 4, points[order], np.full(4, face), yaw[order]


def render():
    NATIVE.mkdir(parents=True, exist_ok=True)
    env = TrioSim()
    try:
        rig = RandomMount(env)
        env.reset("scatter_0")
        for begin in range(0, 720, 12):
            path = NATIVE / f"views-{begin:04d}.npy"
            if path.exists():
                continue
            batch = []
            for i in range(begin, begin + 12):
                _, _, ids, points, faces, yaw = layout(i)
                env.bind(ids)
                set_cubes(env, points, faces, yaw)
                for name in CUBES:
                    env.data.joint(name + "_free").qpos[2] = 0.01994
                rig.vary(SEED, i, shifted=True)
                batch.append(env.frames(["top"])["top"].copy())
            np.save(path.with_suffix(".tmp.npy"), batch)
            path.with_suffix(".tmp.npy").rename(path)
            if (begin + 12) % 120 == 0:
                print(begin + 12, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    render()
