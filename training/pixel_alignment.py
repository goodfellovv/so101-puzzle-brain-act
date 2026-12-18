"""Measure confirmation after actual development releases and check original goals."""

import sys

import mujoco
import numpy as np
import torch

from brain_act.pixel import EMPTY, PUT, FineAlignment, Match, load, tensor
from pixel_render import PixelSim
from task import Goal, score


@torch.inference_mode()
def measure(version):
    old = load("checkpoints/pixel-v7.pt").brain
    new = load("checkpoints/pixel-v7.pt").brain
    weight = torch.load(version, weights_only=True)
    if "projection" in weight:
        new.board.fine = FineAlignment()
        new.board.fine.load_state_dict(weight)
    else:
        new.board.match = Match()
        new.board.match.load_state_dict(weight)
    s = PixelSim()
    ok = []
    try:
        for i in [1, 2, 3, 4, 5]:
            a = np.load(f"outputs/pixel/v7dev{i}.npz")
            q, l, g = a["qpos"], a["latent"], a["goal"]
            s.reset("scatter_0")
            for j in np.flatnonzero(np.diff(l[:, 0])) + 1:
                if not PUT <= l[j, 0] < EMPTY:
                    continue
                cube, f, _, k = g[j].tolist()
                s.data.qpos[:] = q[min(j + 155, len(q) - 1)]
                mujoco.mj_forward(s.model, s.data)
                obs = tensor(s.frames(["top"])["top"])
                target = score(s, Goal(cube, f, 0, k))
                values = [float(m.board(obs, f)[k]) for m in (old, new)]
                print(
                    i,
                    j,
                    k,
                    target["success"],
                    round(target["center_error_mm"], 2),
                    round(target["yaw_error_deg"], 2),
                    np.round(values, 3),
                )
                ok.append([i, target["success"], *values])
    finally:
        s.close()
    z = np.array(ok)
    pos, neg = z[:, 1] == 1, z[:, 1] == 0
    p = pos & (z[:, 0] < 5)
    print("first four", int(p.sum()), (z[p, 2:] > 0.72).sum(0))
    print(
        "all",
        int(pos.sum()),
        (z[pos, 2:] > 0.72).sum(0),
        "false positive",
        int(neg.sum()),
        (z[neg, 2:] > 0.72).sum(0),
    )


if __name__ == "__main__":
    measure(sys.argv[1])
