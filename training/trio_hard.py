"""Refine hard wrist examples mined only from independent training renderings."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import OUT, dataset, prepare
from training.kit_foreign_hand import DATA
from training.trio_focus import (
    Focus,
    crop,
    measure,
    proposals,
    score,
    train_sample,
    view,
)
from training.trio_projection import encode, rows
from training.trio_reference import prints
from training.trio_transfer import read
from training.trio_wrist_data import data


@torch.no_grad()
def cache(m, group):
    x, y, start = group
    fields = []
    for i in range(0, len(y), 8):
        ids = slice(i, i + 8)
        guess = start[ids].flatten(0, 1)
        rgb, _ = crop(
            x[ids].repeat_interleave(4, 0), guess[:, :2], torch.zeros(len(guess))
        )
        truth = y[ids].flatten(0, 1)
        delta = (truth[:, :2] - guess[:, :2]) / 0.004
        phi = 4 * truth[:, 3]
        target = torch.cat([delta, torch.stack([phi.cos(), phi.sin()], -1)], 1)
        now = m(rgb, guess[:, 2:])
        error = (now - target).square().sum(1)
        initial = (target - F.pad(guess[:, 2:], (2, 0))).square().sum(1)
        weight = 1 + (6 * error).clamp(0, 4) + (2 * initial).clamp(0, 2)
        valid = delta.norm(dim=-1) < 2
        fields.append(
            (rgb[valid].half(), guess[valid, 2:], target[valid], weight[valid])
        )
    batch = tuple(torch.cat(v) for v in zip(*fields, strict=True))
    print("cache", len(batch[0]), "hard", int((batch[-1] >= 5).sum()), flush=True)
    return batch


def sample(mine):
    rgb, initial, truth, w = mine
    ids = torch.multinomial(w, 64, replacement=True)
    return rgb[ids].float(), initial[ids], truth[ids]


def fit():
    torch.manual_seed(315421)
    v = view()
    m = Focus()
    m.load_state_dict(read("k49"))
    x, y, a, b = torch.load(DATA, weights_only=True, mmap=True)
    k, t = dataset("dev")
    dev = [(k[:, 1], t, proposals(v, k[:, 1], t)), (a, b, proposals(v, a, b, True))]
    best = score(m, dev)
    old, label = dataset("train")
    base = (old[:, 1], label, None)
    q, r = data()
    other = (q, r, proposals(v, q, r, True))
    mixed = (x, y, proposals(v, x, y, True))
    mine = [cache(m, group) for group in (other, mixed)]
    opt = torch.optim.AdamW(m.parameters(), lr=0.00028)
    last = 0
    for it in range(1, 901):
        which = it % 6
        if which in (0, 1, 2):
            rgb, axis, truth = sample(mine[int(which == 2)])
        else:
            rgb, axis, truth = train_sample([base, other, mixed][which - 3])
        out = m(rgb, axis)
        loss = F.smooth_l1_loss(out, truth, beta=0.18)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it in (250, 500):
            opt.param_groups[0]["lr"] *= 0.5
        if it % 100 == 0:
            print("step", it, end=" ")
            result = score(m, dev)
            if result < best:
                last, best = it, result
                torch.save(m.state_dict(), OUT / "k53.pt")
            if best[0] == 0 or it - last >= 300:
                break
    print("best", last, best, "gate", best[0] == 0, flush=True)
    if last:
        print(checksum(OUT / "k53.pt"), flush=True)


def evaluate(digest):
    if digest != checksum(OUT / "k53.pt"):
        raise ValueError("Vision changed")
    m = Focus()
    m.load_state_dict(read("k53"))
    v = view()
    new = encode(F.linear(rows(prints(2)), read("k45")[1]))
    v.appearance.keys = nn.Parameter(torch.cat([v.appearance.keys, new]))
    x, y = dataset("trio-dev")
    dev = x[:, 1], y, proposals(v, x[:, 1], y)
    print(
        "K53 transfer, per family and total gross", measure(m, dev, False), flush=True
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
