"""Offline-only counterfactual releases near a previously completed square."""

import mujoco
import numpy as np

from brain_act.chunks import release
from expert.expert import set_state
from sim import CUBES, FACE_NORMALS, FACE_RIGHT, Sim
from task import Goal, cell_xy, score, yaw_of
from training.rollin import diagnostics, step


def measure():
    s = Sim(render=False)
    w = dict(np.load("checkpoints/T10.npz"))
    results = []
    try:
        for part in (0, 8):
            f = np.load(f"data/D04{part}.npz")
            for (m, a, b), state in zip(f["meta"], f["states"], strict=True):
                if m % 4 != 2 or a == 9:
                    continue
                g = a if b == 9 else b
                for h in (-1, 0, 1):
                    for neighbor in (0, 1):
                        set_state(s, state)
                        if neighbor:
                            j = s.data.joint(CUBES[3] + "_free")
                            j.qpos[:2] = cell_xy(s, 3) + [0.00055, -0.00055]
                            j.qpos[3:] = [1, 0, 0, 0]
                            j.qvel[:] = 0
                            mujoco.mj_forward(s.model, s.data)
                        d, _, r, _ = diagnostics(s, 2)
                        face = int(np.argmax(FACE_NORMALS @ r[2]))
                        expected = h * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
                        step(s, release(w, 2, g, d, h))
                        v = score(s, Goal(2, face, expected, 2))
                        valid = v["success"] and (
                            not neighbor or score(s, Goal(3, 0, 0, 3))["success"]
                        )
                        results.append(
                            (g, h, neighbor, int(valid), v["center_error_mm"])
                        )
        z = np.asarray(results)
        for g in (-1, 0, 1):
            for h in (-1, 0, 1):
                for neighbor in (0, 1):
                    group = z[(z[:, :3] == [g, h, neighbor]).all(1)]
                    print(
                        g,
                        h,
                        neighbor,
                        int(group[:, 3].sum()),
                        "/",
                        len(group),
                        "median mm",
                        round(float(np.median(group[:, 4])), 3),
                    )
        np.savez_compressed("data/vla/neighbors.npz", results=z)
    finally:
        s.close()


if __name__ == "__main__":
    measure()
