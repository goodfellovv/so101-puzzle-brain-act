"""Generate independent print populations and measure whole-inventory errors."""

import argparse
from pathlib import Path

import numpy as np
import torch

from brain_act.detail import ContrastHead
from training.kit_data import prepare
from training.trio_sources import art
from training.unseen_consider_check import extract, render
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

TRAIN = ("u125-fit", 650704, 7101781, 16)
DEV = ("u125-dev", 209518, 60213398, 8)


def twins(seed, face, side):
    rng = np.random.default_rng([seed, face, 516])
    tiles = art(seed, face, side)
    main = tiles[int(rng.integers(4))]
    shared = np.stack([np.rot90(main, int(k)) for k in rng.integers(4, size=4)])
    amount = rng.uniform(0.1, 0.50) if seed % 2 else rng.uniform(0.50, 0.83)
    exposure = rng.uniform(0.85, 1.15, (4, 1, 1, 1))
    return np.clip((amount * shared + (1 - amount) * tiles) * exposure, 0, 255).astype(
        np.uint8
    )


def config(group):
    name, first, seed, groups = group
    return {
        "first": first,
        "seed": seed,
        "groups": groups,
        "dest": Path("outputs/unseen", name),
        "painter": twins,
    }


def inputs(group):
    name, _, _, n = group
    all_groups = [read(DATA / f"{name}-{g:02d}.pt") for g in range(n)]
    x, b, y = [torch.cat(items) for items in zip(*all_groups, strict=True)]
    assert int(y.sum()) == n * 200 and y.shape == (n * 100, 4)
    return x, b, y


@torch.inference_mode()
def measure(head, resolver, items):
    x, b, y = items
    logits = (
        b
        if resolver is None
        else torch.cat(
            [resolver(f, r) for f, r in zip(x.split(32), b.split(32), strict=True)]
        )
    )
    p = logits[:, 2, :]
    count = head.count(p.sigmoid().sort(-1).values).argmax(-1)
    truth = y.sum(1)
    bad = ((p > 0) != y).any(1) | (count != truth)
    wrong = [int((bad & (truth == k)).sum()) for k in range(5)]
    return (
        sum(wrong),
        wrong,
        int(((truth != 4) & (count == 4)).sum()),
        int((y & (p <= 0)).any(1).sum()),
    )


def report():
    prepare()
    net = ContrastHead()
    net.load_state_dict(read(MODELS / "u20.pt"))
    learn = measure(net, None, inputs(TRAIN))
    print("training", learn, "development", measure(net, None, inputs(DEV)), flush=True)
    print("actionable", learn[0] >= 50 and learn[1][4] >= 10, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["render", "extract", "check"])
    mode = p.parse_args().job
    if mode == "render":
        for group in (TRAIN, DEV):
            render(**config(group))
    elif mode == "extract":
        for group in (TRAIN, DEV):
            extract(**config(group), name=group[0])
        report()
    else:
        report()
