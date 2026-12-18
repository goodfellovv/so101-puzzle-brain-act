"""Aggregate teacher outcomes on stalled visual states of the current policy."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import load, tensor
from pixel_layout import layout
from pixel_render import PixelSim
from task import COMMANDS


@torch.no_grad()
def collect(s, policy):
    rng = np.random.default_rng(85512)
    b = policy.brain
    xs = []
    labels = []
    for i in range(24):
        fruit = list(COMMANDS)[i % 6]
        layout(s, 927435, i, fruit)
        policy.reset()
        _, goal = b(COMMANDS[fruit], tensor(s.frames(["top"])["top"]))
        pos = s.data.joint(f"cube_{goal.cube}_free").qpos
        q = s.data.qpos[:6].copy()
        for k in range(8):
            if k == 4:
                pos[:2] = [0.39, 0.24]
            s.data.qpos[:6] = q + rng.uniform(
                [-0.52, -0.13, -0.15, -0.15, -0.4, 0],
                [0.15, 0.13, 0.15, 0.15, 0.4, 0.45],
            )
            mujoco.mj_forward(s.model, s.data)
            patch = b.patch(tensor(s.frames(["top"])["top"]))
            xs.append((patch - b.reference).abs() * 3)
            labels.append(int(k >= 4))
    return torch.cat(xs), torch.tensor(labels)


@torch.no_grad()
def check(s, policy):
    record = np.load("outputs/pixel/dev.npz")
    policy.reset()
    s.reset("scatter_0")
    history = []
    for j, q in enumerate(record["qpos"][::5]):
        s.data.qpos[:] = q
        mujoco.mj_forward(s.model, s.data)
        name, goal = policy.brain(
            str(record["command"]), tensor(s.frames(["top"])["top"])
        )
        if name != "continue":
            history.append((j * 5, name, goal))
            if name == "stop":
                break
    print(history)
    if [v[1] for v in history] != ["start", "next", "next", "next", "stop"]:
        raise RuntimeError("Regression on dev history")


def train():
    torch.manual_seed(25564)
    policy = load("checkpoints/pixel-v1.pt")
    s = PixelSim()
    try:
        x, t = collect(s, policy)
        scorer = policy.brain.board.motion
        with torch.no_grad():
            print("before", int((scorer(x).softmax(-1)[:, 1][t == 0] > 0.175).sum()))
        opt = torch.optim.AdamW(scorer.parameters(), lr=0.004)
        for i in range(100):
            loss = F.cross_entropy(scorer(x), t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                p = scorer(x).softmax(-1)[:, 1]
                if (p[t == 0] < 0.09).float().mean() > 0.95 and (
                    p[t == 1] > 0.6
                ).float().mean() > 0.9:
                    break
        print("after", i, float(p[t == 0].mean()), float(p[t == 1].mean()))
        check(s, policy)
        torch.save(
            {"brain": policy.brain.state_dict(), "act": policy.act.state_dict()},
            "checkpoints/pixel-v2.pt",
        )
    finally:
        s.close()


if __name__ == "__main__":
    train()
