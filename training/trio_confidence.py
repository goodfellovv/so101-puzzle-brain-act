"""Preserve inventory judgements when peaks are weak but rank is unchanged."""

import argparse

import torch

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, prepare
from training.kit_reject import CACHE
from training.trio_inventory import objective
from training.trio_presence import evaluate
from training.trio_transfer import read


def fade(x, bias, scale):
    relative = x[..., 1] * scale
    absolute = x[..., 2] - x[..., 1] + relative - bias / 10
    p = (10 * relative).softmax(-1)
    return torch.stack(
        [p, relative, absolute, x[..., 3], p * (3 * x[..., 3]).sigmoid(), x[..., 5]], -1
    )


@torch.no_grad()
def metric(m, inputs):
    results = []
    for side, (s, t) in enumerate(inputs):
        values = [m.decode(z) for z in s.split(16)]
        p, n = (torch.cat(v) for v in zip(*values, strict=True))
        good = ((p > 0) == t.bool()).all(-1) & (n.argmax(-1) == t.sum(-1))
        full = t.sum(-1) == 4
        results.append((int(good[:, int(side > 0) :].sum()), int(good[full].sum())))
    (old, a), (new, b), (low, c) = results
    error = max(0, 497 - old) + max(0, 492 - new) + max(0, 472 - low)
    error += 2 * (max(0, 101 - a) + max(0, 97 - b) + max(0, 97 - c))
    print("known procedural stress", results, "excess", error, flush=True)
    return error, -(old + new + low + a + b + c)


def fit():
    torch.manual_seed(128241)
    m = load(OUT / "k34.pt").brain.inventory
    m.load_state_dict(read("k48"))
    x, y, v, t, a, b, _, _ = torch.load(CACHE, weights_only=True)
    (u, r), (c, d) = [
        torch.load(ROOT / f"k48-{i}.pt", weights_only=True) for i in [0, 1]
    ]
    dev = [(v, t), (c, d), (fade(c, 7, 0.7), d)]
    opt = torch.optim.AdamW(m.parameters(), lr=0.0016)
    best, last = (1e6, 1e6), 0
    for it in range(601):
        if it % 25 == 0:
            print("update", it, end=" ")
            result = metric(m, dev)
            if result < best:
                last, best = it, result
                torch.save(m.state_dict(), OUT / "k52.pt")
            if best[0] == 0 or it - last >= 150 or it == 600:
                break
        ids = torch.randint(len(u), (72,))
        bias = 9 * torch.rand(72, 1, 1)
        scale = 1 - 0.42 * torch.rand(72, 1, 1)
        extra = (fade(u[ids], bias, scale), r[ids])
        loss = objective(m, extra, 56) + 0.4 * objective(m, (u, r), 24)
        loss += 0.7 * objective(m, (x, y), 48) + 0.17 * objective(m, (a, b), 16)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
    print(
        "best", last, best, "gate", best[0] == 0, checksum(OUT / "k52.pt"), flush=True
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate, "k52")
    else:
        fit()
