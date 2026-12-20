"""Reward-only regrasp decisions. A compact training environment, never imported at run time."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.autonomous import InHandPolicy
from training.auto_reference import OUT, setup
from training.train_brain import ALL, TRANSFORMS, Z, token


def offline_environment():
    # Physical outcomes per combination of cell, grip and orientation at release.
    records = np.load("data/float/chains.npy").reshape(-1, 14)
    singles = np.vstack([np.load(f"data/float/shrink_{v}.npy") for v in ("old", "new")])
    prob = np.zeros((4, 4, 3))
    for k in range(36):
        a = records[records[:, 4] == k]
        b = singles[singles[:, 0] == k]
        if len(a) + len(b) > 0:
            prob[k // 9, (k // 3) % 3, k % 3] = (
                a[:, 10 + k // 9].sum() + b[:, -1].sum() + 1
            ) / (len(a) + len(b) + 2)
    # These are the effects of individual skills, with no preferred decisions.
    rotate = np.array([[token(t @ r) for t in TRANSFORMS] for r in ALL])
    facing = np.array(
        [
            [
                np.array_equal(np.linalg.matrix_power(Z, yaw) @ r, np.eye(3))
                for yaw in range(-1, 2)
            ]
            for r in ALL
        ]
    )
    return (
        torch.tensor(rotate),
        torch.tensor(facing),
        torch.tensor(prob, dtype=torch.float32),
    )


def experience():
    rot, face, prob = offline_environment()
    states = torch.cartesian_prod(torch.arange(24), torch.arange(4), torch.arange(4))
    k, c, h = states.T
    starts = torch.arange(len(states))
    poses = torch.eye(24)[k], torch.eye(4)[c], torch.eye(4)[h]
    nxt = starts[:, None].repeat(1, 6)
    nxt[:, :3] = torch.arange(len(states)).reshape(24, 4, 4)[
        rot[k], c[:, None], torch.arange(3)
    ]
    gain = torch.zeros(len(k), 6)
    gain[:, 3:] = 2 * face[k] * prob[c, h] - 1
    terminal = torch.arange(6)[None] >= 3
    return poses, nxt, gain, terminal


@torch.no_grad()
def assess(model, env, verbose=False):
    x, nxt, gain, done = env
    policy = model(*x).argmax(-1)
    ids = torch.arange(len(policy))
    first = ids % 4 == 3
    count = torch.zeros_like(ids)
    ended = torch.zeros_like(ids, dtype=torch.bool)
    reward = torch.full_like(ids, -1, dtype=torch.float32)
    for _ in range(8):
        a = policy[ids]
        terminal = done[0, a]
        reward = torch.where(~ended & terminal, gain[ids, a], reward)
        ended |= terminal
        count += ~ended
        ids = nxt[ids, a]
    ok = reward > 0
    if verbose:
        print(
            "valid",
            int(ok.sum()),
            "/ 384 initial",
            int(ok[first].sum()),
            "/ 96 turns",
            round(count[first].float().mean().item(), 3),
            "max",
            int(count.max()),
            "estimated end success",
            round(float((1 + reward[first].mean()) / 2), 3),
            "cycles",
            int((~ended).sum()),
            flush=True,
        )
    return bool(ok.all() and count[first].float().mean() <= 3 and count.max() <= 5)


def train():
    setup()
    env = experience()
    x, nxt, gain, done = env
    m = InHandPolicy()
    old = deepcopy(m)
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    assess(m, env, True)
    for k in range(2400):
        with torch.no_grad():
            future = old(*x).amax(1)[nxt]
            target = gain + 0.91 * future * (~done)
        value = m(*x)
        loss = F.smooth_l1_loss(value, target, beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (k + 1) % 40 == 0:
            old.load_state_dict(m.state_dict())
            if assess(m, env) or (k + 1) % 400 == 0:
                print("training updates", k + 1, flush=True)
                if assess(m, env, True):
                    torch.save(m.state_dict(), OUT / "u07.pt")
                    return
    raise RuntimeError("No valid policy in budget")


if __name__ == "__main__":
    train()
