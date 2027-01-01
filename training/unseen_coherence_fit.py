"""Fit ACT's last visual layers on a curriculum of crowded and edge observations."""

import argparse

import torch
from torch.nn import functional as F

from evaluate import checksum
from library_scene import ROOT
from reference_policy import build
from reference_setup import MANIFEST
from training.kit_data import prepare
from training.unseen_coherence import DEV, batches, render
from training.unseen_focus import features, groups, score
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from unseen_setup import install

TRAIN = (6318462, 845341, 16, "u85")
TEST = (7924738, 756360, 12, "u86")


def base():
    return build(
        install(read(MODELS / "u58-package.pt"), ROOT / "dogs.zip", MANIFEST)
    ).act


def load(config):
    return read(DATA / f"{config[-1]}-focus.pt")


@torch.inference_mode()
def extract(config):
    prepare()
    act = base()
    path = DATA / f"{config[-1]}-focus.pt"
    if not path.exists():
        values = []
        for n, (frames, y) in enumerate(batches(act, config)):
            a, b, c = frames.float().permute(0, 1, 4, 2, 3).unbind(1)
            grid, color, _ = act.adapt.grid(
                a / 255, act.adapt.initial().expand(len(a), -1)
            )
            pair = torch.stack(
                [act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1
            )
            enc = (act.attention.fuse(pair) - 0.55) * 3
            f = features(act, enc, y)
            use = y[..., 5] == 0
            idx = torch.arange(n * 2, n * 2 + len(y))[:, None]
            edge = (idx % 8 >= 4) & (torch.arange(4) == 3)
            values.append(tuple(z[use.flatten()] for z in f) + (edge[use],))
            if (n + 1) % 24 == 0:
                print(2 * (n + 1), "frames", flush=True)
        data = tuple(torch.cat(t) for t in zip(*values, strict=True))
        torch.save(data, path.with_suffix(".tmp.pt"))
        path.with_suffix(".tmp.pt").rename(path)
    print(checksum(path), flush=True)
    net = act.focus.branches
    answer = assess(net, load(config))
    if config == DEV:
        assert answer[0][:2] == (73, 9) and answer[1][:2] == (37, 3)


def assess(net, data):
    edge = data[-1]
    core = data[:-1]
    return score(net, core, "free"), score(net, tuple(x[edge] for x in core), "margin")


def holdouts():
    return [
        groups("dev", "trio-dev"),
        tuple(x[13 * 48 * 4 :] for x in groups("synthetic-train")),
        groups("procedural"),
        groups("neighbors"),
    ]


def train():
    prepare()
    torch.manual_seed(43251373)
    dest = MODELS / "u85.pt"
    if dest.exists():
        raise FileExistsError(dest)
    dev = load(DEV)
    train = load(TRAIN)
    test = holdouts()
    limit = (25, 28, 60, 21)
    net = base().focus.branches.train()
    only = [p for branch in net for p in branch.mix.parameters()]
    net.requires_grad_(False)
    for p in only:
        p.requires_grad_(True)
    base_values = [score(net, t, "base") for t in test]
    source = (
        groups("train", "trio-train"),
        tuple(t[: 13 * 48 * 4] for t in groups("synthetic-train")),
        train[:-1],
    )
    weight = [(t[-1][:, :2].norm(dim=-1) <= 2).float() for t in source]
    weight[-1] *= 1 + 3 * train[-1].float()
    opt = torch.optim.AdamW(only, lr=0.0013)
    best = None
    last = 0
    for i in range(1, 501):
        opt.zero_grad()
        for branch in net:
            batch = []
            for t, w, count in zip(
                source, weight, (32, 48, 48 if i <= 100 else 96), strict=True
            ):
                ix = torch.multinomial(w, count, replacement=True)
                batch.append([part[ix] for part in t])
            z, q, initial, target = (torch.cat(x) for x in zip(*batch, strict=True))
            pred = branch(F.dropout(z, 0.06), q, initial)
            err = F.smooth_l1_loss(pred, target, beta=0.38, reduction="none")
            loss = err[:, :2].mean() + 0.2 * err[:, 2:].mean()
            loss.backward()
        torch.nn.utils.clip_grad_norm_(only, 2.0)
        opt.step()
        if i in (175, 325):
            opt.param_groups[0]["lr"] *= 0.5
        if not i % 25:
            free, edge = assess(net, dev)
            other = [score(net, t, "prior") for t in test]
            valid = all(
                a[0] <= b and a[1] <= ref[1]
                for a, b, ref in zip(other, limit, base_values, strict=True)
            )
            valid &= free[1] <= 9 and edge[1] <= 3
            passed = valid and free[0] <= 60 and edge[0] <= 28
            key = (not passed, not valid, free[0] + edge[0], free[2] + edge[2])
            if best is None or key < best:
                best, last = key, i
                torch.save(net.state_dict(), dest)
            print(i, "best", last, "passed", passed, flush=True)
            if passed or i - last >= 125:
                break
    print("chosen", last, best, checksum(dest), "passed", not best[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("render", "features", "train"))
    p.add_argument("--split", choices=("train", "dev", "test"), default="train")
    args = p.parse_args()
    conf = {"dev": DEV, "train": TRAIN, "test": TEST}[args.split]
    if args.job == "render":
        render(conf)
    elif args.job == "features":
        extract(conf)
    else:
        train()
