"""Combine outcomes and turn cost offline. The live ACT receives two trained MLPs."""

import numpy as np
import torch

from evaluate import checksum
from reference_policy import build
from training.closed_risk import distill, solve, validation
from training.float_route import evaluate, incidence, rates
from training.kit_data import prepare
from training.neural_core import hot
from training.unseen_grip_data import DATA, MODELS
from training.unseen_landing import run


@torch.no_grad()
def read(m):
    c, p, k = torch.cartesian_prod(torch.arange(4), torch.arange(24), torch.arange(4)).T
    actions = (
        m.policy(hot(p, 24), hot(c, 4), hot(k, 4)).argmax(-1).numpy().reshape(4, 24, 4)
    )
    c, d, p = torch.cartesian_prod(torch.arange(4), torch.arange(2), torch.arange(24)).T
    x = torch.cat([hot(p, 24), hot(c, 4), hot(d, 2), hot(torch.zeros_like(d), 2)], 1)
    alt = m.strategy.effort(x).argmax(-1).bool().numpy().reshape(4, 2, 24)
    ticks, end, *_ = evaluate(actions, rates())
    variants = incidence()[1]
    codes = np.where(alt, end[:, variants], end[:, None, :])
    steps = np.where(alt, ticks[:, variants], ticks[:, None, :])
    print(
        "counts",
        np.bincount(codes[1].flatten(), minlength=18)[9:],
        "mean",
        steps.mean(),
        "max",
        steps.max(),
        flush=True,
    )
    return actions, alt, codes, steps


def risk(data, idx=-1):
    y = rates()
    y[9:18] = 1
    for code in np.unique(data[:, 1]).astype(int):
        x = data[data[:, 1] == code]
        y[code] = 1 - x[:, idx].mean()
    return y


def train():
    prepare()
    torch.manual_seed(780053)
    state = torch.load(MODELS / "u11.pt", weights_only=True)
    m = build(state).act
    actions, alt, codes, steps = read(m)
    base = codes[1].copy()
    cost = risk(np.load(DATA / "landing.npy"))
    best = (cost[base].mean(), int(steps.sum()))
    picked = None
    for weight in np.linspace(0.002, 0.18, 60):
        a, b, c, t = solve(cost, weight, 0)
        n = int(steps.sum() - steps[1].sum() + t[1].sum())
        if n > 192 * 2.15 or t[1].max() > 4:
            continue
        key = (cost[c[1]].mean(), n)
        if key < best:
            best = key
            picked = (a[1], b[1], c[1])
    print("train", cost[base].mean(), best, flush=True)
    if picked is None:
        print("no improvement")
        return
    actions[1], alt[1], codes[1] = picked
    validation(actions, alt, codes)
    distill(m, actions, alt)
    fitted = read(m)[2]
    np.testing.assert_array_equal(fitted, codes)
    result = {
        k: v
        for k, v in m.state_dict().items()
        if k.startswith(("policy.", "strategy.effort."))
    }
    dest = MODELS / "u12.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.save(result, dest)
    print("saved", checksum(dest), flush=True)
    measure = run(True)
    failure, damage = risk(measure), risk(measure, -2)
    a, b = failure[base].mean(), failure[codes[1]].mean()
    x, y = damage[base].mean(), damage[codes[1]].mean()
    print(
        "error",
        a,
        b,
        "neighbor",
        x,
        y,
        "passed",
        a > 0 and b <= 0.7 * a and y <= x,
        flush=True,
    )


if __name__ == "__main__":
    train()
