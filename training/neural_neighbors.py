"""Paired physical assay on training states only. No acceptance or development data."""

import mujoco
import numpy as np
import torch

from brain_act.neural import load
from expert.expert import set_state
from pixel_render import PixelSim
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from task import Goal, cell_xy, score, yaw_of
from training.neural_probe import image
from training.neural_readout import C
from training.rollin import diagnostics, step


def populate(s, state, c, reverse):
    set_state(s, state)
    occupied = []
    for j, key in enumerate(CUBES):
        if j == c:
            continue
        joint = s.data.joint(key + "_free")
        spot = cell_xy(s, j)
        if (j < c) ^ reverse:
            occupied.append(j)
            spot = (
                spot + np.array([-1 if j % 2 == 0 else 1, 1 if j < 2 else -1]) * 0.00052
            )
        else:
            spot = [0.55, j * 0.093]
        joint.qpos[:] = [*spot, 0.01994, 1, 0, 0, 0]
        joint.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)
    return occupied


@torch.inference_mode()
def run():
    torch.backends.nnpack.set_flags(False)
    s = PixelSim()
    m = load(C + "guarded.pt").act.contact
    src = np.load("data/hierarchy/motor2.npz")
    z = src["x"]
    beta = np.linalg.pinv(np.c_[np.ones(len(z)), z]) @ src["y"].reshape(36, len(z), -1)
    results = []
    try:
        for part in (0, 8):
            f = np.load(f"data/D04{part}.npz")
            for idx, ((key, g, h), state) in enumerate(
                zip(f["meta"], f["states"], strict=True)
            ):
                if g == 9:
                    continue
                c = key % 4
                last = (g if h == 9 else h) + 1
                possible = (
                    m.motor(
                        torch.cat(
                            [
                                torch.eye(4)[c].expand(24, -1),
                                torch.eye(24),
                                torch.eye(4)[last].expand(24, -1),
                            ],
                            1,
                        )
                    )
                    .argmax(1)
                    .unique()
                    .tolist()
                )
                for rot in possible:
                    if rot < 3:
                        continue
                    code = c * 9 + last * 3 + rot - 3
                    for rev in (False, True):
                        neighbors = populate(s, state, c, rev)
                        d, _, r, held = diagnostics(s, c)
                        if not held:
                            continue
                        face = int(np.argmax(FACE_NORMALS @ r[2]))
                        expected = (rot - 4) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
                        rgb = image(s.frames(["wrist"])["wrist"])[:, :, ::2, ::2]
                        shift = float(m.vision(rgb)[1])
                        y = (np.array([1.0, shift]) @ beta[code]).reshape(-1, 6)
                        y[abs(y[:, 5]) < 0.001, 5] = 0.32
                        step(s, y)
                        v = score(s, Goal(c, face, expected, c))
                        valid = v["success"] and all(
                            score(s, Goal(j, 0, 0, j))["success"] for j in neighbors
                        )
                        err = (s.data.body(CUBES[c]).xpos[:2] - cell_xy(s, c)) * 1000
                        results.append(
                            (code, rev, valid, v["center_error_mm"], *err, d[1], shift)
                        )
                if idx % 14 == 13:
                    print("part", part, idx + 1, len(results), flush=True)
    finally:
        s.close()
    out = np.array(results)
    for code in np.unique(out[:, 0]):
        rows = out[out[:, 0] == code]
        a = rows[rows[:, 1] == 0]
        b = rows[rows[:, 1] == 1]
        print(
            "label",
            int(code) + 22,
            len(a),
            int(a[:, 2].sum()),
            int(b[:, 2].sum()),
            "median",
            np.median(a[:, 4:6], axis=0).round(2).tolist(),
            flush=True,
        )
    for rev in (0, 1):
        a = out[out[:, 1] == rev]
        print(
            "reverse",
            rev,
            "ok",
            int(a[:, 2].sum()),
            "of",
            len(a),
            "median",
            round(float(np.median(a[:, 3])), 3),
            flush=True,
        )
    np.save("outputs/neural/neighbor_results.npy", out)


if __name__ == "__main__":
    run()
