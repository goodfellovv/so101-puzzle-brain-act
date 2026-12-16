"""Generate labelled wrist views from training-only holds, never from acceptance logs."""

from pathlib import Path

import cv2
import mujoco
import numpy as np

from expert.expert import set_state
from sim import CUBES, Sim
from training.rollin import diagnostics
from training.train_brain import ALL

OUT = Path("data/vla/hand.npz")


def collect():
    holds = [[] for _ in range(4)]
    for p in (0, 8):
        f = np.load(f"data/D04{p}.npz")
        for (m, a, b), state in zip(f["meta"], f["states"], strict=True):
            holds[m % 4].append(state)
    s = Sim(light_render=True)
    views = []
    try:
        # Distinct reached states. Initial pickup and each regrasp family.
        for h in (0, 8, 17, 26, 6, 23):
            for c in range(4):
                set_state(s, holds[c][h])
                R = diagnostics(s, c)[2]
                mat = s.data.body(CUBES[c]).xmat.copy().reshape(3, 3) @ R.T
                joint = s.data.joint(CUBES[c] + "_free")
                for k, ori in enumerate(ALL):
                    mujoco.mju_mat2Quat(joint.qpos[3:], (mat @ ori).ravel())
                    mujoco.mj_forward(s.model, s.data)
                    rgb = s.frames(["wrist"])["wrist"]
                    views.append(
                        cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
                    )
                print("hold", h, c, len(views))
            np.savez_compressed(
                OUT, images=np.asarray(views).reshape(-1, 4, 24, 120, 160, 3)
            )
    finally:
        s.close()


if __name__ == "__main__":
    collect()
