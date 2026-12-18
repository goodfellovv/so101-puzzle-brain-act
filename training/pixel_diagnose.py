"""Measure misses only on development recordings, without feeding poses back."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.pixel import EMPTY, PUT, TURN, load, tensor
from pixel_render import PixelSim
from task import Goal, score
from training.rollin import diagnostics
from training.train_brain import token


@torch.no_grad()
def analyze(paths):
    s = PixelSim()
    m = load("checkpoints/pixel-v3.pt").act
    try:
        for path in paths:
            print(path)
            s.reset("scatter_0")
            log = np.load(path)
            q, latent, goals = log["qpos"], log["latent"], log["goal"]
            for i in np.r_[0, np.flatnonzero(np.diff(latent[:, 0])) + 1]:
                code = int(latent[i, 0])
                if code >= EMPTY or code < TURN:
                    continue
                cube, face, _, cell = goals[i]
                s.data.qpos[:] = q[i]
                mujoco.mj_forward(s.model, s.data)
                d, _, rot, _ = diagnostics(s, cube)
                wrist = tensor(s.frames(["wrist"])["wrist"])
                ori, delta = m.grasp.vision(wrist[:, :, ::2, ::2])
                details = [
                    int(i),
                    code,
                    "offset",
                    round(float(d[1]), 3),
                    "estimate",
                    round(float(delta[0, 0]), 3),
                    "orientation",
                    token(rot),
                    int(ori.argmax()),
                ]
                if code >= PUT:
                    s.data.qpos[:] = q[min(i + 150, len(q) - 1)]
                    mujoco.mj_forward(s.model, s.data)
                    result = score(s, Goal(cube, face, 0, cell))
                    details.extend(
                        [
                            "placed",
                            result["success"],
                            round(result["center_error_mm"], 2),
                            round(result["yaw_error_deg"], 2),
                            result["face_up"],
                        ]
                    )
                print(*details)
    finally:
        s.close()


if __name__ == "__main__":
    analyze(sorted(Path("outputs/pixel").glob("v3dev*.npz")))
