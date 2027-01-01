"""Measure the learned comparison on a new family, including the actual ACT query."""

import argparse

import numpy as np
import torch

from brain_act.comparison import ComparativeView
from training.kit_data import prepare
from training.trio_sources import art
from training.unseen_coherence import batches, render
from training.unseen_compare import error, load, score
from training.unseen_comparison_check import model
from training.unseen_grip_data import DATA, MODELS
from training.unseen_neighbor_check import predict
from training.unseen_rivals import collect, prepare_actor
from training.unseen_texture import read

CONFIG = (6020381, 7615011, 16, "u112")


def painted(seed, face, side):
    rng = np.random.default_rng([seed, face, 94])
    tiles = art(seed, face, side)
    main = tiles[int(rng.integers(4))]
    spun = np.stack([np.rot90(main, int(k)) for k in rng.integers(4, size=4)])
    amount = rng.uniform(0.1, 0.42) if seed % 2 else rng.uniform(0.53, 0.80)
    exposure = rng.uniform(0.87, 1.12, (4, 1, 1, 1))
    return np.clip((amount * spun + (1 - amount) * tiles) * exposure, 0, 255).astype(
        np.uint8
    )


@torch.inference_mode()
def verify():
    prepare()
    data = load(CONFIG[-1])
    head = model()
    direct = score(head, data)
    base = score(None, data)
    print("original", base, "comparison", direct, flush=True)
    act = prepare_actor()
    act.attention = ComparativeView(
        act.attention, head, read(MODELS / "u99-package.pt")["core"]["field"]
    )
    x, d, a, free = data
    gross = misses = 0
    count = 0
    for frames, labels in batches(act, CONFIG, painted):
        batch = slice(count, count + len(frames))
        choice = head(x[batch]).argmax(-1, True)
        distances = d[batch].gather(-1, choice).squeeze(-1)
        angles = a[batch].gather(-1, choice).squeeze(-1)
        order = labels[:, :, 4].long().argsort(1)
        observed = predict(act, frames, labels)
        _, result, turn = observed[torch.arange(len(order))[:, None], order].unbind(-1)
        # independent execution with an actual query, including the local CNN
        torch.testing.assert_close(result, distances, rtol=0.0001, atol=0.001)
        torch.testing.assert_close(turn, angles, rtol=0.0001, atol=0.02)
        gross += int(((result > 10) & free[batch]).sum())
        misses += int((error(result, turn) & free[batch]).sum())
        count += len(frames)
        if count % 48 == 0:
            print("verified", count, flush=True)
    assert (gross, misses) == direct[:2] and count == 768 and int(free.sum()) == 1920
    groups = torch.arange(len(free)) // 48 % 2
    for k in [0, 1]:
        subset = tuple(v[groups == k] for v in data)
        print(
            k, "before", score(None, subset), "after", score(head, subset), flush=True
        )
    ok = gross <= 0.85 * base[0] and direct[2] <= 2 and misses <= base[1]
    print("passed", ok, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["render", "test"])
    if p.parse_args().task == "render":
        render(CONFIG, painted, train=False)
    else:
        if not (DATA / f"{CONFIG[-1]}.pt").is_file():
            collect(CONFIG, painted)
        verify()
