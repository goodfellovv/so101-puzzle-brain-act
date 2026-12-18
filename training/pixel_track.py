"""Re-estimate failures with a moving time window, using only development trajectories."""

import itertools
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import ADVANCE, CONTINUE, RETRY, SKIP, Tracking, load, mlp, tensor
from pixel_layout import layout
from pixel_render import PixelSim
from task import COMMANDS


@torch.no_grad()
def collect(brain):
    store = Path("outputs/pixel/track.pt")
    if store.exists():
        return torch.load(store, weights_only=True)
    env = PixelSim()
    train = []
    try:
        # Plenty of positive stationary profiles, including moving empty hands.
        rng = np.random.default_rng(77238)
        for i in range(120):
            layout(env, 20123, i, list(COMMANDS)[i % 6])
            q = env.data.qpos[:6].copy()
            for c in range(4):
                env.data.qpos[:6] = q + rng.uniform(-1, 1, 6) * [
                    0.56,
                    0.18,
                    0.18,
                    0.1,
                    0.2,
                    0.26,
                ]
                mujoco.mj_forward(env.model, env.data)
                obs = tensor(env.frames(["top"])["top"])
                x, _ = brain.tracking.features(brain.attention, obs, c)
                train.append((x, True, -1, -1))
        for i in [1, 2, 3]:
            log = np.load(f"outputs/pixel/v7dev{i}.npz")
            q, goal = log["qpos"], log["goal"]
            env.reset("scatter_0")
            for j in range(0, len(goal), 5):
                c = int(goal[j, 0])
                env.data.qpos[:] = q[j]
                mujoco.mj_forward(env.model, env.data)
                obs = tensor(env.frames(["top"])["top"])
                x, _ = brain.tracking.features(brain.attention, obs, c)
                at_table = abs(q[j, 6 + c * 7 + 2] - 0.02) < 0.002
                train.append((x, bool(at_table), i, j))
            print("observations", i, len(train), flush=True)
    finally:
        env.close()
    x, y, index, tick = zip(*train)
    z = [torch.cat(x), torch.tensor(y).float(), torch.tensor(index), torch.tensor(tick)]
    torch.save(z, store)
    return z


def train(brain):
    torch.manual_seed(44511)
    brain.tracking = Tracking()
    x, y, index, _tick = collect(brain)
    train = (index < 3).nonzero().flatten()
    net = brain.tracking.visible
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(500):
        ids = train[torch.randint(len(train), (96,))]
        pred = net(x[ids]).flatten()
        loss = F.binary_cross_entropy_with_logits(pred, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 100 == 99:
            with torch.no_grad():
                scores = net(x[index == 3]).flatten().sigmoid()
                valid = y[index == 3]
                print(
                    "presence",
                    i + 1,
                    int(((scores > 0.5) == valid.bool()).sum()),
                    len(scores),
                    flush=True,
                )
                if ((scores > 0.5) == valid.bool()).float().mean() > 0.984:
                    break
    brain.outcome = mlp(6, 64, 4)
    opt = torch.optim.AdamW(brain.outcome.parameters(), lr=0.018)
    for i in range(950):
        z = torch.rand(512, 6)
        z[:, 0] *= 7.5
        z[:, 1] = z[:, 1].square()
        z[:, 2] = z[:, 2].square()
        z[:, 3] = torch.randint(3, (len(z),)) / 2
        y = torch.full((len(z),), CONTINUE)
        # Present but not moving, including any previous displacement.
        failed = ((z[:, 0] > 1.03) & (z[:, 5] > 0.73)) | (z[:, 0] > 6.72)
        y[failed] = RETRY
        y[failed & (z[:, 3] > 0.75)] = SKIP
        y[(z[:, 2] > 0.72) & (z[:, 0] > 0.3)] = ADVANCE
        pred = brain.outcome(z)
        opt.zero_grad()
        F.cross_entropy(pred, y).backward()
        opt.step()


@torch.no_grad()
def check(actor):
    env = PixelSim()
    try:
        for i in [1, 2, 3]:
            log = np.load(f"outputs/pixel/v7dev{i}.npz")
            goal, q = log["goal"], log["qpos"]
            cmd = str(log["command"])
            steps = np.r_[0, np.flatnonzero(np.diff(goal[:, 0])) + 1, len(goal)]
            env.reset("scatter_0")
            for start, end in itertools.pairwise(steps):
                brain = actor.brain
                brain.reset()
                for j in range(start, end + 1, 5):
                    env.data.qpos[:] = q[j]
                    mujoco.mj_forward(env.model, env.data)
                    obs = tensor(env.frames(["top"])["top"])
                    event, target = brain(cmd, obs)
                    if j == start:
                        print("attempt", i, j, goal[j, 0], target, flush=True)
                    if event in ("retry", "skip"):
                        raise RuntimeError(f"interrupted at {j} on dev {i}")
                    if event in ("next", "stop"):
                        break
    finally:
        env.close()


def main():
    source = "checkpoints/pixel-v7.pt"
    actor = load(source)
    train(actor.brain)
    bundle = torch.load(source, weights_only=True)
    bundle["brain"] = actor.brain.state_dict()
    torch.save(bundle, "checkpoints/pixel-track.pt")
    check(actor)


if __name__ == "__main__":
    main()
