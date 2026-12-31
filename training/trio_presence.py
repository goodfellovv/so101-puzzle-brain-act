"""Train membership on procedurally mixed artwork, never on future kit images."""

from argparse import ArgumentParser

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT, inventory
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import OUT, dataset, frame, prepare
from training.kit_reject import CACHE
from training.trio_inventory import objective
from training.trio_projection import encode, rows
from training.trio_reference import prints
from training.trio_sources import TrainingSim
from training.trio_transfer import availability, evidence, read


def memory(prints):
    return encode(F.linear(rows(prints), read("k45")[0]))


@torch.inference_mode()
def collect(save_frames=False):
    brain = load(OUT / "k34.pt").brain
    view = brain.view
    old = view.appearance.keys.detach().clone()
    s = TrainingSim()
    try:
        rig = RandomMount(s)
        for test, groups, n, seed, art in [
            (0, 8, 96, 58717342, 6485021),
            (1, 4, 64, 76427812, 1816041),
        ]:
            features = []
            for group in range(groups):
                cards = [s.register(k, art + group * 2 + k) for k in (0, 1)]
                views = memory(torch.cat(cards))
                view.appearance.keys = torch.nn.Parameter(torch.cat([old[:24], views]))
                source, labels = [], []
                for j in range(n):
                    i = n * group + j
                    rng = np.random.default_rng([seed, i, 876])
                    ids = inventory(rng, i % 2, (i // 2) % 5)
                    s.reset("scatter_0")
                    s.bind(ids)
                    p, f, yaw = sample(seed, i)
                    set_cubes(s, p, f, yaw)
                    for name in CUBES:
                        s.data.joint(name + "_free").qpos[2] = 0.01994
                    rig.vary(seed, i, shifted=True, train=not test)
                    img = frame(s, "top")
                    grid, color, _ = brain.adapt.grid(img, brain.adapt.initial())
                    rgb = brain.adapt.sample(img, grid, color)
                    x = view.fuse(rgb[:, None].expand(-1, 2, -1, -1, -1))
                    source.append((255 * x).round().clamp(0, 255).byte())
                    labels.append(np.column_stack([p, f, yaw, ids + 4]))
                y = torch.tensor(np.stack(labels), dtype=torch.float32)
                if save_frames:
                    torch.save(
                        (torch.cat(source), y, view.appearance.keys.detach().clone()),
                        ROOT / f"k54-{test}-{group}.pt",
                    )
                else:
                    features.append(evidence(brain, torch.cat(source), y))
                print("data", seed, group + 1, "groups", flush=True)
            if save_frames:
                continue
            bank = tuple(torch.cat(t) for t in zip(*features, strict=True))
            torch.save(bank, ROOT / f"k48-{test}.pt")
    finally:
        s.close()


@torch.no_grad()
def score(m, dev, held):
    results = []
    for side, (s, t) in enumerate((dev, held)):
        values = [m.decode(z) for z in s.split(16)]
        p, n = (torch.cat(v) for v in zip(*values, strict=True))
        good = ((p > 0) == t.bool()).all(-1) & (n.argmax(-1) == t.sum(-1))
        full = t.sum(-1) == 4
        results.append(
            (int(good[:, side:].sum()), int(good[full].sum()), int(full.sum()))
        )
    (old, a, _), (new, b, k) = results
    print("known procedural", results, flush=True)
    miss = (
        max(0, 497 - old)
        + max(0, 101 - a) * 2
        + max(0, 472 - new)
        + max(0, int(np.ceil(k * 0.95)) - b) * 2
    )
    return miss, -(old + a + new + b)


def fit():
    torch.manual_seed(479028)
    m = load(OUT / "k34.pt").brain.inventory
    x, y, v, t, a, b, _, _ = torch.load(CACHE, weights_only=True)
    train, held = [torch.load(ROOT / f"k48-{i}.pt", weights_only=True) for i in [0, 1]]
    best, last = (1e6, 1e6), 0
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for it in range(601):
        if it % 25 == 0:
            print("update", it, end=" ")
            result = score(m, (v, t), held)
            if result < best:
                last, best = it, result
                torch.save(m.state_dict(), OUT / "k48.pt")
            if best[0] == 0 or it - last >= 150 or it == 600:
                break
        loss = (
            objective(m, train, 64)
            + 0.74 * objective(m, (x, y), 48)
            + 0.12 * objective(m, (a, b), 16)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
    print(
        "best", last, best, "gate", best[0] == 0, checksum(OUT / "k48.pt"), flush=True
    )


@torch.no_grad()
def evaluate(digest, key="k48"):
    if digest != checksum(OUT / (key + ".pt")):
        raise ValueError("Membership model changed")
    m = load(OUT / "k34.pt").brain
    m.inventory.load_state_dict(read(key))
    view = m.view.appearance
    view.keys = torch.nn.Parameter(torch.cat([view.keys, memory(prints(2))]))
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
    p = ArgumentParser()
    p.add_argument("command", choices=["collect", "fit", "evaluate"])
    p.add_argument("--digest")
    args = p.parse_args()
    if args.command == "collect":
        collect()
    elif args.command == "fit":
        fit()
    else:
        evaluate(args.digest)
