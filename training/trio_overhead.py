"""Refine overhead visual proposals using disjoint synthetic print collections."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, dataset, prepare
from training.kit_local import examples
from training.trio_presence import memory
from training.trio_reference import prints
from training.trio_transfer import availability, evidence, read


def groups(test):
    return [
        torch.load(ROOT / f"k54-{int(test)}-{i}.pt", weights_only=True, mmap=True)
        for i in range(4 if test else 8)
    ]


def base():
    m = load(OUT / "k34.pt").brain
    m.inventory.load_state_dict(read("k48"))
    return m


@torch.no_grad()
def metric(m, old, held):
    out = []
    for group in (old, held):
        scores = []
        for x, y, keys in group:
            m.view.appearance.keys = torch.nn.Parameter(keys)
            scores.append(evidence(m, x, y))
        inputs = tuple(torch.cat(v) for v in zip(*scores, strict=True))
        p, n = m.inventory.decode(inputs[0])
        target = inputs[1][:, : p.size(1)]
        correct = ((p > 0) == target.bool()).all(-1) & (n.argmax(-1) == target.sum(-1))
        full = target.sum(-1) == 4
        out.append(
            (correct.sum(0).tolist(), (int(correct[full].sum()), int(full.sum())))
        )
    (p, (a, _)), (q, (b, _)) = out
    original = sum(p[:2])
    novel = sum(q[1:])
    print("known procedural", original, a, novel, b, flush=True)
    miss = (
        max(0, 497 - original)
        + max(0, 501 - novel)
        + max(0, 101 - a) * 2
        + max(0, 100 - b) * 2
    )
    return miss, -(original + a + novel + b)


def fit():
    torch.manual_seed(785120)
    brain = base()
    app = brain.view.appearance
    old, t = dataset("dev")
    # Keep K01 calibration in its original two-set memory.
    old_dev = [(old[:, 0], t, app.keys.detach().clone())]
    train = groups(False)
    held = groups(True)
    images, y = dataset("train")
    net = brain.view.propose
    opt = torch.optim.AdamW(net.parameters(), lr=0.00015)
    best, last = (1e6, 1e6), 0
    for it in range(601):
        if it % 100 == 0:
            print("step", it, end=" ", flush=True)
            result = metric(brain, old_dev, held)
            if result < best:
                last, best = it, result
                torch.save(net.state_dict(), OUT / "k54.pt")
            if best[0] == 0 or it - last >= 300 or it == 600:
                break
        if it % 3:
            frame, labels, _ = train[int(torch.randint(len(train), (1,)))]
        else:
            frame, labels = images[:, 0], y
        inp, r, target = examples(frame, labels)
        pred = net(inp).flatten(1)
        err = (
            (pred[:, 1:] - target).square().mul(torch.tensor([5, 5, 0.6, 0.6])).sum(-1)
        )
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], (-r.square() / 9).exp())
        loss += (err * (r < 4.2)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        if it == 300:
            opt.param_groups[0]["lr"] *= 0.5
    print(
        "best", last, best, "gate", best[0] == 0, checksum(OUT / "k54.pt"), flush=True
    )


def evaluate(digest):
    if digest != checksum(OUT / "k54.pt"):
        raise ValueError("Overhead model changed")
    m = base()
    m.view.propose.load_state_dict(read("k54"))
    app = m.view.appearance
    app.keys = torch.nn.Parameter(torch.cat([app.keys, memory(prints(2))]))
    x, y = dataset("trio-dev")
    scores, full = availability(m.inventory, evidence(m, x[:, 0], y))
    print(
        "transfer",
        scores,
        "full",
        full,
        "gate",
        scores[2] >= 246 and full[0] >= 62,
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        fit()
