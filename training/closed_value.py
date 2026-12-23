"""Offline empirical return model. No transition model is exported to the ACT."""

import numpy as np
import torch

from brain_act.autonomous import InHandPolicy
from brain_act.neural import mlp
from training.closed_data import OUT, prepare
from training.float_route import evaluate, incidence, rates
from training.neural_core import fit, hot


def bellman(cost=0.025, feedback=None):
    if feedback is not None and cost == 0.025:
        variants = incidence()[1]
        for penalty in np.arange(0.03, 0.121, 0.005):
            q, choices = bellman(penalty, feedback)
            n = evaluate(q.argmax(-1), rates())[0]
            count = np.where(choices, n[:, variants], n[:, None, :])
            if count.mean() <= 2.15 and count.max() <= 4:
                return q, choices
        raise RuntimeError("no feasible operating point")
    moves, alternatives, terminal = incidence()
    risk = rates().reshape(4, 3, 3)
    if feedback is not None:
        for i in np.unique(feedback[:, 2]).astype(int):
            group = feedback[feedback[:, 2] == i]
            risk.flat[i] = (20 * risk.flat[i] + len(group) - group[:, -1].sum()) / (
                20 + len(group)
            )
    rewards = np.full((4, 24, 4, 6), -1.0)
    for a, end in enumerate(terminal):
        rewards[:, end, :3, 3 + a] = 1 - risk[:, :, a]
    for _ in range(12):
        rewards[:, :, :, :3] = (
            rewards.max(-1)[:, moves, np.arange(3)][:, :, None, :] - cost
        )
    value = rewards.max(-1)[:, :, 3]
    alt = value[:, alternatives] > value[:, None, :] + 0.012
    return rewards, alt


def train(feedback=None):
    prepare()
    rewards, alt = bellman(feedback=feedback)
    h = InHandPolicy()
    c, k, g = torch.cartesian_prod(torch.arange(4), torch.arange(24), torch.arange(4)).T
    x = torch.cat([hot(k, 24), hot(c, 4), hot(g, 4)], 1)
    fit(
        h.values,
        x,
        torch.tensor(rewards.argmax(-1).reshape(-1, 1)),
        [6],
        steps=1800,
        lr=0.012,
    )
    choose = mlp(32, 96, 2)
    a, b, d, s = torch.cartesian_prod(
        torch.arange(4), torch.arange(24), torch.arange(2), torch.arange(2)
    ).T
    inp = torch.cat([hot(b, 24), hot(a, 4), hot(d, 2), hot(s, 2)], 1)
    goals = torch.from_numpy(alt)[a, d, b].long() ^ s
    fit(choose, inp, goals[:, None], [2], steps=1800, lr=0.012)
    policy = h.values(x).argmax(-1).numpy().reshape(4, 24, 4)
    turns, end, _, _ = evaluate(policy, rates())
    moves, alternatives, terminal = incidence()
    for c, k, g in np.ndindex(4, 24, 4):
        for _ in range(6):
            action = policy[c, k, g]
            if action >= 3:
                assert (
                    g < 3
                    and terminal[action - 3] == k
                    and rates()[9 * c + 3 * g + action - 3] < 1
                )
                break
            k, g = moves[k, action], action
        else:
            raise RuntimeError("cycle")
    preference = (
        choose(inp)
        .argmax(-1)
        .numpy()
        .reshape(4, 24, 2, 2)[:, :, :, 0]
        .transpose(0, 2, 1)
    )
    n = np.where(preference, turns[:, alternatives], turns[:, None, :])
    codes = np.where(preference, end[:, alternatives], end[:, None, :])
    print(
        "valid policies 384/384, turns mean/max",
        n.mean(),
        n.max(),
        "estimated release risk",
        rates()[codes].mean(),
    )
    print("turn counts", np.bincount(n.flatten()), "end coverage", np.unique(codes))
    assert n.mean() <= 2.15 and n.max() <= 4
    torch.save(
        (h.state_dict(), choose.state_dict()),
        OUT / ("strategy.pt" if feedback is None else "revised.pt"),
    )


if __name__ == "__main__":
    train()
