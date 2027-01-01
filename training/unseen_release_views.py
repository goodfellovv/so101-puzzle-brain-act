"""Render held states without importing a policy or giving the controller any labels."""

from pathlib import Path

import numpy as np

from training.closed_mount import RandomMount
from trio_scene import TrioSim

DEST = Path("outputs/unseen/depth27")
SEED = 54080617


def render():
    poses = np.load(DEST / "poses.npy")
    env = TrioSim()
    try:
        rig = RandomMount(env)
        env.reset("scatter_0")
        home = env.data.qpos.copy()
        for start in range(0, len(poses), 32):
            block = []
            for i, pose in enumerate(poses[start : start + 32], start):
                env.bind(np.arange(4) + 4 * (i % 3))
                views = []
                for q in (home, pose):
                    env.data.qpos[:] = q
                    rig.vary(SEED, i, shifted=True)
                    views.append(env.frames(["wrist"])["wrist"].copy())
                block.append(views)
            np.save(DEST / f"views-{start:03}.npy", np.asarray(block))
            print(start + len(block), "pairs of views", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    render()
