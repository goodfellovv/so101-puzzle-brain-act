"""Offline empirical policy learning from measured in-hand alternatives."""

from itertools import product

import numpy as np
import torch

from brain_act.floating import load
from training.closed_data import DATA, OUT, prepare
from training.closed_order import distribution
from training.float_route import evaluate, incidence, rates
from training.neural_core import fit, hot


def records(stem):
    return np.vstack([np.load(DATA / f"landing-{stem}-{i}.npy") for i in [0, 1]])


def risk(a):
    # Prior pseudo-count from older physical placements, and a penalty for
    # large residuals even when a release just passes the threshold.
    r = rates()
    p = np.ones_like(r)
    for k in np.unique(a[:, 1]).astype(int):
        x = a[a[:, 1] == k]
        e = (np.linalg.norm(x[:, 7:9], axis=1) / 2).clip(0, 1)
        p[k] = (16 * r[k] + (1 - x[:, 12]).sum() + 0.15 * (e**2).sum()) / (16 + len(x))
    return p


def solve(p, cost, margin):
    moves, variants, terminal = incidence()
    w = np.full((4, 24, 4, 6), -10.0)
    for j, k in enumerate(terminal):
        v = p.reshape(4, 3, 3)[:, :, j]
        w[:, k, :3, 3 + j] = np.where(v == 1, -10, 1 - v)
    for _ in range(12):
        w[:, :, :, :3] = w.max(-1)[:, moves, np.arange(3)][:, :, None, :] - cost
    v = w.max(-1)[:, :, 3]
    alt = v[:, variants] > v[:, None, :] + margin
    n, end, _, _ = evaluate(w.argmax(3), rates())
    codes = np.where(alt, end[:, variants], end[:, None, :])
    ticks = np.where(alt, n[:, variants], n[:, None, :])
    return w.argmax(-1), alt, codes, ticks


def optimize(p):
    rows = [{} for _ in range(4)]
    for cost in np.arange(0.02, 0.171, 0.0025):
        for margin in (0.0, 0.012):
            action, choice, codes, ticks = solve(p, cost, margin)
            for i in range(4):
                if ticks[i].max() > 4:
                    continue
                count = ticks[i].sum()
                x = (p[codes[i]].sum(), action[i], choice[i], codes[i])
                if count not in rows[i] or rows[i][count][0] > x[0]:
                    rows[i][count] = x
    possible = (z for z in product(*[list(t) for t in rows]) if sum(z) <= 192 * 2.15)
    best = min(
        possible, key=lambda z: (sum(rows[i][k][0] for i, k in enumerate(z)), sum(z))
    )
    print("training turns", sum(best) / 192, "by cell", best)
    return tuple(
        np.stack([rows[i][k][j] for i, k in enumerate(best)]) for j in (1, 2, 3)
    )


def distill(net, action, alt):
    cell, pose, prev = torch.cartesian_prod(
        torch.arange(4), torch.arange(24), torch.arange(4)
    ).T
    inputs = torch.cat([hot(pose, 24), hot(cell, 4), hot(prev, 4)], 1)
    fit(
        net.policy.values,
        inputs,
        torch.tensor(action.reshape(-1, 1)),
        [6],
        steps=1800,
        lr=0.011,
    )
    assert np.array_equal(
        net.policy.values(inputs).argmax(-1).numpy().reshape(4, 24, 4), action
    )
    cell, pose, d, s = torch.cartesian_prod(
        torch.arange(4), torch.arange(24), torch.arange(2), torch.arange(2)
    ).T
    x = torch.cat([hot(pose, 24), hot(cell, 4), hot(d, 2), hot(s, 2)], 1)
    y = torch.from_numpy(alt)[cell, d, pose].long() ^ s
    fit(net.strategy.effort, x, y[:, None], [2], steps=1800, lr=0.011)
    assert torch.equal(net.strategy.effort(x).argmax(-1), y)


def validation(action, alt, codes, max_mean=2.15):
    moves, variants, terminal = incidence()
    n, end, _, _ = evaluate(action, rates())
    for c, k, g in np.ndindex(4, 24, 4):
        for _ in range(8):
            a = action[c, k, g]
            if a >= 3:
                assert (
                    g < 3
                    and terminal[a - 3] == k
                    and rates()[9 * c + 3 * g + a - 3] < 1
                )
                break
            k, g = moves[k, a], a
        else:
            raise RuntimeError("non-terminating policy")
    expected = np.where(alt, end[:, variants], end[:, None, :])
    assert np.array_equal(codes, expected)
    ticks = np.where(alt, n[:, variants], n[:, None, :])
    print("verified states 384/384, turns mean/max", ticks.mean(), ticks.max())
    assert ticks.mean() <= max_mean and ticks.max() <= 4


def compare(code, previous, test):
    rows = {}
    for m in np.unique(test[:, 1]).astype(int):
        rows[m] = 1 - test[test[:, 1] == m, 12].mean()
    results = []
    for name, p in [("before", previous), ("after", code)]:
        r = np.mean([rows[m] for m in p.ravel()])
        results.append(r)
        print(
            name,
            "weighted miss risk",
            round(float(r), 5),
            "frequencies",
            np.bincount(p.ravel(), minlength=36),
        )
    print(
        "relative benefit",
        round(1 - results[1] / results[0], 5),
        "passed",
        results[1] <= results[0] * 0.85,
    )
    return results


def train():
    prepare()
    p = risk(records("learn-compare"))
    baseline = distribution(np.load(DATA / "order.npy"))
    action, alt, codes = optimize(p)
    print("training cost", p[baseline].mean(), p[codes].mean())
    net = load(OUT / "compare.pt")
    distill(net.act, action, alt)
    validation(action, alt, codes)
    torch.save(net.state_dict(), OUT / "reliable.pt")
    compare(codes, baseline, records("check-compare-calibrated"))


if __name__ == "__main__":
    train()
