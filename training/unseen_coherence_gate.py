"""Learn a soft mixture of the two frozen focus readouts on common-colour prints."""

import argparse

import torch
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_coherence_fit import DEV, TEST, TRAIN, assess, base, holdouts, load
from training.unseen_coherence_layers import Compound, ContextGate
from training.unseen_focus import score
from training.unseen_grip_data import MODELS
from training.unseen_texture import read


def model(gate):
    return Compound(base().focus.branches, read(MODELS / "u85.pt"), gate).eval()


def fit():
    prepare()
    torch.manual_seed(8318032)
    dest = MODELS / "u87.pt"
    if dest.exists():
        raise FileExistsError(dest)
    dev = load(DEV)
    _, query, initial, _, target = load(TRAIN)
    test = holdouts()
    limit = (25, 28, 60, 21)
    net = model(ContextGate().state_dict())
    baseline = [score(net.general, t, "original") for t in test]
    gate = net.gate.train()
    positive = target.nonzero().flatten()
    negative = (~target).nonzero().flatten()
    opt = torch.optim.AdamW(gate.parameters(), lr=0.008)
    best = None
    last = 0
    for i in range(1, 601):
        idx = torch.cat([x[torch.randint(len(x), (64,))] for x in (positive, negative)])
        opt.zero_grad()
        out = gate(query[idx], initial[idx])
        y = target[idx].float()
        F.binary_cross_entropy_with_logits(out[:, 0], y).backward()
        opt.step()
        if i % 25:
            continue
        free, edge = assess(net, dev)
        other = [score(net, t, "prior") for t in test]
        valid = all(
            a[0] <= b and a[1] <= ref[1]
            for a, b, ref in zip(other, limit, baseline, strict=True)
        )
        valid &= free[1] <= 9 and edge[1] <= 3
        passed = valid and free[0] <= 60 and edge[0] <= 28
        key = (not passed, not valid, free[0] + edge[0], free[2] + edge[2])
        if best is None or key < best:
            best, last = key, i
            torch.save(gate.state_dict(), dest)
        print(i, "best", last, "passed", passed, flush=True)
        if passed or i - last >= 175:
            break
    print("chosen", last, best, checksum(dest), "passed", not best[0], flush=True)


@torch.no_grad()
def check():
    prepare()
    net = model(read(MODELS / "u87.pt"))
    a, b = assess(net.general, load(TEST))
    x, y = assess(net, load(TEST))
    print(
        "passed",
        x[0] <= 0.92 * a[0]
        and y[0] <= 0.88 * b[0]
        and x[1] <= a[1]
        and y[1] <= b[1]
        and x[2] <= a[2]
        and y[2] < b[2],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check() if p.parse_args().check else fit()
