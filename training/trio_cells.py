"""Learn placement checks on varied art, with no held-out collection in optimization."""

from argparse import ArgumentParser

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT
from training.closed_mount import RandomMount
from training.kit_board import sample_board
from training.kit_data import OUT, prepare
from training.trio_projection import by_command, rows
from training.trio_reference import prints
from training.trio_sources import TrainingSim
from training.trio_transfer import read


def references(source):
    return by_command(F.linear(rows(source), read("k45")[2]))


@torch.inference_mode()
def collect():
    brain = load(OUT / "k34.pt").brain
    s = TrainingSim()
    try:
        s.reset("scatter_0")
        rig = RandomMount(s)
        for test, size, groups, seed, art in [
            (False, 96, 8, 47154491, 602410),
            (True, 48, 4, 80177961, 912074),
        ]:
            pairs, states = [], []
            for group in range(groups):
                cards = s.register(0, art + group)
                s.register(1, art + groups + group)
                ref = references(cards)
                for j in range(size):
                    i = j + group * size
                    label = i % 6
                    result, truth = sample_board(
                        brain, s, rig, seed, i, label, not test
                    )
                    pairs.append(torch.stack([result, ref[label]], 1))
                    states.append(truth)
                print("data", seed, len(pairs), flush=True)
            bank = torch.cat(pairs), torch.tensor(np.concatenate(states))
            torch.save(bank, ROOT / f"k47-{int(test)}.pt")
    finally:
        s.close()


def source_pairs(novel=False):
    key, n, split = ("dogs-board", 6, 384) if novel else ("board", 12, 768)
    x, y = torch.load(ROOT / (key + ".pt"), weights_only=True, mmap=True)
    reference = references(prints(2) if novel else torch.cat([prints(0), prints(1)]))
    if novel:
        x, y = x[split:], y[split:]
        split = 0
    z = torch.stack([x, reference[torch.arange(len(x)) % n]], 2).flatten(0, 1)
    return (z[: 4 * split], y.flatten()[: 4 * split]), (
        z[4 * split :],
        y.flatten()[4 * split :],
    )


@torch.no_grad()
def quality(board, cases):
    x, y = cases
    z = torch.cat([board.compare(s) for s in x.split(48)]) > 0

    def rate(test):
        return float(z[test].float().mean())

    true, shift, yaw, other = (rate(v) for v in (y == 0, y == 1, y == 2, y >= 3))
    ok = true >= 0.94 and shift <= 0.25 and other <= 0.01
    print("rates", [round(v, 4) for v in (true, shift, yaw, other)], ok, flush=True)
    error = max(0, 0.94 - true) + max(0, shift - 0.25) + 2 * max(0, other - 0.01)
    return error, -true + 0.55 * shift + 0.12 * yaw + 2 * other


def fit():
    torch.manual_seed(457310)
    board = load(OUT / "k34.pt").brain.board
    orig, dev = source_pairs()
    train, held = [
        torch.load(ROOT / f"k47-{int(i)}.pt", weights_only=True, mmap=True)
        for i in [0, 1]
    ]
    opt = torch.optim.AdamW(board.verify.parameters(), lr=0.00027)
    best, last = (1e3, 1e3), 0
    for it in range(501):
        if it % 25 == 0:
            print("step", it, flush=True)
            result = tuple(
                sum(v)
                for v in zip(quality(board, dev), quality(board, held), strict=True)
            )
            if result < best:
                last, best = it, result
                torch.save(board.verify.state_dict(), OUT / "k47.pt")
            if best[0] == 0 or it - last >= 150 or it == 500:
                break
        data = []
        for x, y in (train, orig):
            ids = torch.randint(len(x), (40,))
            data.append((x[ids], y[ids]))
        rgb, true = (torch.cat(v) for v in zip(*data, strict=True))
        score = board.compare(rgb)
        loss = F.binary_cross_entropy_with_logits(score, (true == 0).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(
        "best", last, best, "gate", best[0] == 0, checksum(OUT / "k47.pt"), flush=True
    )


def evaluate(digest):
    if digest != checksum(OUT / "k47.pt"):
        raise ValueError("Checker changed")
    m = load(OUT / "k34.pt").brain.board
    m.verify.load_state_dict(read("k47"))
    quality(m, source_pairs(True)[1])


if __name__ == "__main__":
    prepare()
    p = ArgumentParser()
    p.add_argument("command", choices=["collect", "fit", "evaluate"])
    p.add_argument("--digest")
    args = p.parse_args()
    if args.command == "evaluate":
        evaluate(args.digest)
    elif args.command == "collect":
        collect()
    else:
        fit()
