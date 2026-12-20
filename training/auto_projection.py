"""Fit the sensor-conditioned six-output projection by collecting U04 teacher labels."""

import numpy as np
import torch

from brain_act.autonomous import JointProjection, load_grasp
from training.auto_reference import DATA, OUT, setup


def draw(size, example, n):
    pool = torch.randint(len(example), (size,))
    state = torch.eye(n)[torch.randint(n, (size,))]
    state[: size // 4] = torch.randn(size // 4, n).softmax(1)
    q = torch.randn(size, 6)
    target = q + torch.randn_like(q) * torch.rand(size, 1)
    vision = torch.randn(size, 3) * 5
    k = size // 2
    trace = example[pool[:k], :]
    q[:k] = trace[:, :6]
    target[:k] = trace[:, 6:12]
    vision[:k] = trace[:, -3:]
    return state, target, q, vision


@torch.no_grad()
def train():
    setup()
    m = load_grasp(OUT / "u04.pt")
    example = torch.tensor(
        np.concatenate([np.load(DATA / f"demo{i}.npy") for i in range(8)])
    ).float()
    head = JointProjection(m.motor)
    n = m.poses.query.shape[1]

    x = draw(8192, example, n)
    a, b = head.inputs(*x)
    design = (a[:, :, None] * b[:, None, :]).flatten(1)
    labels = m.motor(*x)
    sol = torch.linalg.lstsq(
        design.double(), labels.double(), driver="gelsd", rcond=1e-8
    ).solution
    head.commands.weight.copy_(sol.T.reshape_as(head.commands.weight))
    x = draw(4096, example, n)
    diff = (m.motor(*x) - head(*x)).abs().max()
    print("max deviation", diff.item(), flush=True)
    assert diff < 1e-4
    m.motor = head
    torch.save(m.state_dict(), OUT / "u06.pt")


if __name__ == "__main__":
    train()
