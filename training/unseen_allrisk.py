"""Train an ACT regrasp policy across all four cells from held-state simulations."""

from itertools import product

import numpy as np
import torch

from evaluate import checksum
from reference_policy import build
from training.closed_risk import distill, solve, validation
from training.float_route import rates
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_more import CODES, run
from training.unseen_risk import read


def risk(data, column=-1, prior=False):
    r = np.ones(36)
    old = rates()
    for code in CODES:
        group = data[data[:, 1] == code]
        assert len(group) == 48
        if prior:
            edge = np.linalg.norm(group[:, 8:10], axis=1).clip(0, 2) / 2
            r[code] = (
                6 * old[code] + (1 - group[:, column]).sum() + 0.1 * (edge**2).sum()
            ) / 54
        else:
            r[code] = 1 - group[:, column].mean()
    return r


def cost(r, trial):
    # Probability of four good releases before the typical time limit,
    # approximating the four initial orientations as independent draws.
    total = np.array([1.0])
    for _, _, codes, turns in trial:
        weights = 1 - r[codes.ravel()]
        dist = np.bincount(turns.ravel(), weights=weights) / len(weights)
        total = np.convolve(total, dist)
    return 1 - total[:12].sum(), sum(t[-1].sum() for t in trial)


def optimize(r, baseline):
    by_cell = [{} for _ in range(4)]
    for proposal in [baseline] + [
        solve(r, w, 0) for w in np.geomspace(0.001, 0.25, 52)
    ]:
        for i, row in enumerate(zip(*proposal, strict=True)):
            _, _, codes, turns = row
            if turns.max() > 4:
                continue
            key = int(turns.sum())
            if key not in by_cell[i] or r[codes].mean() < r[by_cell[i][key][2]].mean():
                by_cell[i][key] = row
    trials = product(*(cell.values() for cell in by_cell))
    best = min(
        (z for z in trials if sum(a[-1].sum() for a in z) <= 192 * 2.3),
        key=lambda x: cost(r, x),
    )
    print(
        "approximate risk",
        cost(r, list(zip(*baseline, strict=True))),
        cost(r, best),
        flush=True,
    )
    return tuple(np.stack(t) for t in zip(*best, strict=True))


def train():
    prepare()
    torch.manual_seed(874321)
    dest = MODELS / "u19.pt"
    if dest.exists():
        raise FileExistsError(dest)
    state = torch.load(MODELS / "u14.pt", weights_only=True, mmap=True)
    m = build(state).act
    old = read(m)
    base = old[2]
    action, alt, codes, _ = optimize(
        risk(np.load(DATA / "scatter.npy"), prior=True), old
    )
    print(
        "used before",
        np.bincount(base.ravel(), minlength=36),
        "after",
        np.bincount(codes.ravel(), minlength=36),
    )
    if np.array_equal(codes, base):
        print("unchanged", flush=True)
        return
    validation(action, alt, codes, max_mean=2.3)
    distill(m, action, alt)
    np.testing.assert_array_equal(read(m)[2], codes)
    result = {
        k: v
        for k, v in m.state_dict().items()
        if k.startswith(("policy.", "strategy.effort."))
    }
    torch.save(result, dest)
    print("saved", checksum(dest), flush=True)


def check():
    prepare()
    state = torch.load(MODELS / "u14.pt", weights_only=True, mmap=True)
    old = read(build(state).act)[2]
    for k, v in torch.load(MODELS / "u19.pt", weights_only=True).items():
        state["base"]["act." + k] = v
    new = read(build(state).act)[2]
    samples = run(True)
    failure, damage = risk(samples), risk(samples, -2)
    a, b = failure[old].mean(), failure[new].mean()
    x, y = damage[old].mean(), damage[new].mean()
    print(
        "error",
        a,
        b,
        "neighbor",
        x,
        y,
        "passed",
        a > 0 and b <= 0.85 * a and y <= x,
        flush=True,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        train()
