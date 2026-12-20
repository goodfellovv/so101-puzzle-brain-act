"""One-time supervision of ACT choices with a penalty for damaging the partial assembly."""

import numpy as np
import torch

from brain_act.floating import load
from training.float_data import OUT
from training.float_route import evaluate, improve, incidence, modes, rates


def choice(labels, risk, step):
    _, variants, _ = incidence()
    n, end, _, _ = evaluate(labels, risk)
    cost = n * step + risk[end]
    prefer = cost[:, variants] + 0.012 < cost[:, None, :]
    length = np.where(prefer, n[:, variants], n[:, None, :])
    modes_ = np.where(prefer, end[:, variants], end[:, None, :])
    return prefer, length, modes_


def metrics(labels, risk, step):
    _pref, duration, terminal = choice(labels, risk, step)
    rng = np.random.default_rng(1287127)
    indices = rng.integers(48, size=(20000, 4))
    basic = rng.uniform(size=(20000, 4)) < 0.17
    default = evaluate(labels, risk)[0]
    turns = np.where(
        basic,
        default[np.arange(4), indices % 24],
        duration.reshape(4, 48)[np.arange(4), indices],
    )
    # Upper estimate of total duration including all 156 ticks of withdrawal.
    time = 4 * (80 + 145 + 156) + 288 * turns.sum(1)
    cost = risk[terminal].mean()
    return np.array(
        [cost, duration.mean(), duration.max(), np.mean(time <= 5000)]
    ), terminal


def trade(labels, risk):
    base = improve(labels, risk)
    before, _ = metrics(base, risk, 1.0)
    print("base risk/turns/max/within", before, flush=True)
    for step in [0.08, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015]:
        target = improve(labels, risk, step)
        score, terminal = metrics(target, risk, step)
        print(
            "cost",
            step,
            "metrics",
            score.round(5),
            "rate change",
            round(1 - score[0] / before[0], 3),
            "last",
            np.bincount(terminal[3].flatten(), minlength=36)[27:],
            flush=True,
        )
        if (
            score[0] <= before[0] * 0.88
            and score[1] <= 2.1
            and score[2] <= 4
            and score[3] >= 0.97
        ):
            yield step, target, choice(target, risk, step)[0]


if __name__ == "__main__":
    torch.set_num_threads(1)
    m = load(OUT / "f26.pt").act
    rows = list(trade(modes(m), rates()))
    print("accepted", [row[0] for row in rows])
