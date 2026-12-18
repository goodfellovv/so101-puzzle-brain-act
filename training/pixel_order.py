"""Distil relative order on training-only simulated dependencies."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import load, tensor
from brain_act.pixel_order import Order
from pixel_layout import layout, sample
from pixel_render import PixelSim
from task import COMMANDS


def teacher(p):
    cells = p.new_tensor(
        [[0.2195, 0.0205], [0.2605, 0.0205], [0.2195, -0.0205], [0.2605, -0.0205]]
    )
    return (p.unsqueeze(-2) - cells).abs().amax(-1) < 0.045


def learn():
    torch.manual_seed(643905)
    order = Order()
    opt = torch.optim.AdamW(order.encode.parameters(), lr=0.009)
    for it in range(600):
        p = torch.rand(256, 2) * 0.24 + torch.tensor([0.10, -0.12])
        xy = p / 0.002 + torch.tensor([-10, 80])
        z = order.encode((xy - 80) / 32)
        loss = F.binary_cross_entropy_with_logits(z, teacher(p).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt = torch.optim.AdamW(
        [*order.select.parameters(), *order.goal.parameters()], lr=0.012
    )
    for it in range(850):
        p = torch.rand(256, 4, 2) * 0.24 + torch.tensor([0.10, -0.12])
        xy = p / 0.002 + torch.tensor([-10, 80])
        present = torch.rand(256, 4) < 0.33
        skip = torch.rand(256, 4) < 0.05
        complete = present | skip
        trouble = teacher(p) & ~torch.eye(4, dtype=torch.bool) & ~present.unsqueeze(2)
        blocked = trouble.any(1)
        remove = trouble.any(2)
        cost = (
            blocked.float() * 6
            - remove.float() * 1.5
            + torch.arange(4)[None] * 0.24
            + complete.float() * 30
        )
        labels = torch.cat([cost, torch.full((256, 1), 10.0)], 1).argmin(1)
        status = torch.cat([present, skip], 1).float()
        status = status * 0.80 + torch.rand_like(status) * 0.2
        scores = order.select(
            torch.cat(
                [order.encode((xy - 80) / 32).sigmoid().detach().flatten(1), status], 1
            )
        )
        codes = torch.randint(5, (256,))
        f = torch.randint(6, (256,))
        cell, face, yaw = order.goal(
            torch.cat([F.one_hot(codes, 5), F.one_hot(f, 6)], 1).float()
        ).split([4, 6, 4], 1)
        loss = (
            F.cross_entropy(scores, labels)
            + F.cross_entropy(cell, codes % 4)
            + F.cross_entropy(face, f)
            + F.cross_entropy(yaw, torch.zeros_like(f))
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return order.eval()


@torch.no_grad()
def check(order):
    from brain_act.pixel import hot

    brain = load("checkpoints/pixel-v2.pt").brain
    s = PixelSim()
    blocked = np.zeros(2, dtype=int)
    near = []
    try:
        for i in range(96):
            seed = 525478
            fruit = list(COMMANDS)[i % 6]
            layout(s, seed, i, fruit)
            frame = tensor(s.frames(["top"])["top"])
            brain.reset()
            _, goal = brain(COMMANDS[fruit], frame)
            z = brain.attention(frame[:, None].expand(-1, 2, -1, -1, -1))[0]
            p = torch.tensor(sample(seed, i)[0])
            errors = (z[0] * 0.002 + torch.tensor([0.02, -0.16]) - p).norm(dim=1)
            near.extend(errors.tolist())
            match = brain.board(frame, goal.face)
            alt = order(
                z, torch.cat([match, torch.zeros(4)])[None], hot(goal.face, 6)[None]
            )[0]
            obj, cell, face, yaw = [int(a.argmax()) for a in alt.split([5, 4, 6, 4])]
            if obj != cell or face != goal.face or yaw != 0:
                raise RuntimeError("incorrect goal")
            obstacles = teacher(p) & ~torch.eye(4, dtype=torch.bool)
            blocked += obstacles.any(0)[[goal.cube, obj]].numpy().astype(int)
    finally:
        s.close()
    print("top within 3mm", sum(x < 0.003 for x in near), len(near), "blocked", blocked)
    if 2 * blocked[1] <= blocked[0]:
        torch.save(order.state_dict(), Path("checkpoints/pixel-order.pt"))


if __name__ == "__main__":
    check(learn())
