"""Generate individual in-hand states for orientation and contact supervision."""

import mujoco
import numpy as np

from expert.expert import set_state
from pixel_render import PixelSim
from sim import CUBES
from training.pixel_data import ROOT
from training.rollin import diagnostics
from training.train_brain import ALL


def collect():
    sim = PixelSim()
    rng = np.random.default_rng(62565)
    labels, images = [], []
    try:
        for i in [0, 8]:
            f = np.load(f"data/D04{i}.npz")
            for (m, prev, last), state in zip(f["meta"], f["states"]):
                c = m % 4
                set_state(sim, state)
                d, _, rot, _ = diagnostics(sim, c)
                mat = sim.data.body(CUBES[c]).xmat.copy().reshape(3, 3) @ rot.T
                j = sim.data.joint(CUBES[c] + "_free")
                xyz = j.qpos[:3].copy()
                for code in rng.choice(24, 10, replace=False):
                    shift = rng.uniform(-2.2, 2.2)
                    j.qpos[:3] = xyz + mat[:, 1] * shift / 1000
                    mujoco.mju_mat2Quat(j.qpos[3:], (mat @ ALL[code]).ravel())
                    mujoco.mj_forward(sim.model, sim.data)
                    images.append(sim.frames(["wrist"])["wrist"][::2, ::2].copy())
                    labels.append((code, d[1] + shift, c, i, m, prev, last))
            print(i, len(images), flush=True)
        np.savez_compressed(ROOT / "hand.npz", rgb=images, label=labels)
    finally:
        sim.close()


if __name__ == "__main__":
    collect()
