"""Supervise the recurrent top network. All discrete labels stay in training."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Controller, text_input
from task import COMMANDS, GOALS
from training.neural_core import fit, hot
from training.neural_probe import assemble
from training.neural_readout import C
from training.pixel_data import ROOT
from training.pixel_order import learn


def labels(m):
    commands = [text_input(s) for s in COMMANDS.values()]
    faces = torch.tensor([GOALS[n][0][1] for n in COMMANDS])
    fit(m.instruction, torch.cat(commands) / 128, faces[:, None], [6], lr=0.009)
    e, i, s = torch.cartesian_prod(torch.arange(5), torch.arange(2), torch.arange(2)).T
    fit(
        m.omit,
        torch.cat([hot(e, 5), i[:, None], s[:, None]], 1),
        (s | ((e == 3) & (i == 1))).long()[:, None],
        [2],
    )
    e, r = torch.cartesian_prod(torch.arange(5), torch.arange(3)).T
    fit(
        m.attempt,
        torch.cat([hot(e, 5), hot(r, 3)], 1),
        torch.where(e == 0, r, (e == 2) * (r + 1).clamp_max(2))[:, None],
        [3],
    )
    e = torch.arange(5)
    fit(
        m.retain,
        torch.eye(5),
        torch.stack([(e == 0) | (e == 2), e == 0], 1).long(),
        [2, 2],
    )
    e, s = torch.cartesian_prod(torch.arange(5), torch.arange(2)).T
    stop = ((e == 1) | (e == 3) | (e == 4)) & (s == 1)
    fit(
        m.emit,
        torch.cat([hot(e, 5), s[:, None]], 1),
        torch.where(stop, 5, e)[:, None],
        [6],
    )


def sequences(m):
    x = torch.rand(2048, 5, dtype=torch.double)
    a, p, s, c, h = x.T
    desired = torch.stack(
        [a + 1 / 250, 0.975 * p + 0.025 * c, 0.917 * s + 0.083 * h], 1
    )
    coeff = torch.linalg.lstsq(F.pad(x, (0, 1), value=1), desired).solution.T
    m.trace.weight.data.copy_(coeff[:, :5])
    m.trace.bias.data.copy_(coeff[:, 5])
    opt = torch.optim.AdamW(m.outcome.parameters(), lr=0.019)
    for it in range(1100):
        x = torch.rand(512, 8)
        x[:, 0] *= 7.5
        x[32:96, 0] *= 0.08
        x[32:96, 2] = 0.88 + 0.12 * torch.rand(64)
        x[:, 1:3] = x[:, 1:3].square()
        k = torch.randint(3, (len(x),))
        x[:, 3:6] = hot(k, 3)
        x[:, 7] = 1.0
        y = torch.zeros(len(x), dtype=torch.long)
        fail = ((x[:, 0] > 1.03) & (x[:, 1] < 0.175)) | (x[:, 0] > 6.72)
        y[fail] = 2
        y[fail & (k == 2)] = 3
        y[(x[:, 2] > 0.72) & (x[:, 0] > 0.3)] = 1
        x[:32] = 0
        x[:32, 6] = torch.rand(32)
        y[:32] = 4
        opt.zero_grad()
        F.cross_entropy(m.outcome(x), y).backward()
        opt.step()
    with torch.no_grad():
        for k in range(3):
            for change, success in [(0, 0), (1, 0), (1, 1)]:
                x = torch.tensor(
                    [
                        [age / 250, change, success, *torch.eye(3)[k], change, 1]
                        for age in range(1800)
                    ]
                )
                y = m.outcome(x).argmax(-1)
                i = int((y != 0).nonzero()[0])
                print(
                    "trial",
                    k,
                    "change",
                    change,
                    "success",
                    success,
                    "tick",
                    i,
                    "class",
                    int(y[i]),
                )
                assert int(y[i]) == (1 if success else 3 if k == 2 else 2)
                assert (
                    10 < i < 125
                    if success
                    else 1450 < i < 1799
                    if change
                    else 226 < i < 330
                )


def train(m):
    m.view.load_state_dict(torch.load(C + "tokens.pt", weights_only=True))
    m.board.load_state_dict(torch.load(C + "board.pt", weights_only=True))
    m.view.grid.data.copy_(torch.from_numpy(np.load(ROOT / "top_grid.npz")["grid"]))
    m.view.mix.data.zero_()
    labels(m)
    sequences(m)
    order = learn()
    m.select.load_state_dict(order.select.state_dict())
    m.goal.load_state_dict(order.goal.state_dict())
    with torch.no_grad():
        x = (
            torch.stack(
                torch.meshgrid(torch.arange(34), torch.arange(34), indexing="xy"), -1
            ).reshape(-1, 2)
            * 4
            + 13.5
        )
        m.occupation.weight.copy_(order.encode((x - 80) / 32).sigmoid())
        i, f = torch.cartesian_prod(torch.arange(5), torch.arange(6)).T
        goals = m.goal(torch.cat([hot(i, 5), hot(f, 6)], 1)).split([4, 6, 4], 1)
        assert all(
            torch.equal(x.argmax(-1), y) for x, y in zip(goals, (i % 4, f, f * 0))
        )
        print("all 30 goals correct")
        torch.save(m.state_dict(), C + "brain.pt")


def package():
    net = Controller()
    net.brain.load_state_dict(torch.load(C + "brain.pt", weights_only=True))
    net.act = assemble()
    torch.save(net.state_dict(), C + "policy.pt")


if __name__ == "__main__":
    torch.manual_seed(30192)
    train(Controller().brain)
    package()
