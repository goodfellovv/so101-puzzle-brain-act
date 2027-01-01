"""Hold out both the registered and the distractor texture sets for inventory tests."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from library_scene import inventory
from pixel_layout import sample, set_cubes
from reference_policy import load
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_projection import encode, rows
from training.trio_sources import TrainingSim, art, printed
from training.unseen_coherence import cloth, reference
from training.unseen_consider import EvidenceSet
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

SEED = 5083257
FIRST = 306217
DEST = Path("outputs/unseen/u91")
GROUPS = 12


def labels(seed, i):
    rng = np.random.default_rng([seed, i, 6108])
    return inventory(rng, 0, i % 5)


def render(*, seed=SEED, first=FIRST, groups=GROUPS, dest=DEST, painter=None):
    prepare()
    dest.mkdir(exist_ok=True, parents=True)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        for group in range(groups):
            substitute(
                env,
                0,
                first + group,
                painter if painter is not None else (cloth if group % 2 else art),
            )
            substitute(env, 1, first + group + 100, art)
            for start in range(group * 100, group * 100 + 100, 20):
                f = dest / f"views-{start:04d}.npy"
                if f.exists():
                    continue
                batch = []
                for i in range(start, start + 20):
                    env.bind(labels(seed, i))
                    env.reset("scatter_0")
                    rig.vary(seed, i, shifted=True)
                    set_cubes(env, *sample(seed, i))
                    batch.append(env.frames(["top"])["top"].copy())
                np.save(f.with_suffix(".tmp.npy"), batch)
                f.with_suffix(".tmp.npy").rename(f)
            print((group + 1) * 100, "scenes", flush=True)
    finally:
        env.close()


@torch.inference_mode()
def extract(
    *, seed=SEED, first=FIRST, groups=GROUPS, dest=DEST, painter=None, name="u91"
):
    prepare()
    net = load(MODELS / "u22.pt").brain
    proj = read(MODELS / "u58-package.pt")["projections"][0]
    for g in range(groups):
        out = DATA / f"{name}-{g:02d}.pt"
        if out.exists():
            continue
        images = (
            reference(first + g, painter)
            if painter
            else (reference if g % 2 else printed)(first + g)
        )
        net.view.appearance.keys[48:].copy_(encode(F.linear(rows(images), proj)))
        batches = []
        for start in range(100 * g, 100 * g + 100, 20):
            pics = torch.from_numpy(
                np.load(dest / f"views-{start:04d}.npy", mmap_mode="c")
            )
            for k, frame in enumerate(pics.split(2)):
                top = frame.permute(0, 3, 1, 2).float() / 255
                grid, white, _ = net.adapt.grid(
                    top, net.adapt.initial().expand(len(frame), -1)
                )
                rgb = net.adapt.sample(top, grid, white)
                _, _, h, identity, _ = net.view(rgb[:, None].expand(-1, 2, -1, -1, -1))
                signals = net.inventory.signals(h, identity)
                logits, _ = net.inventory.decode(signals)
                truth = []
                for i in range(start + k * 2, start + k * 2 + len(frame)):
                    ids = labels(seed, i)
                    t = np.isin(np.arange(4), ids)
                    assert t.sum() == i % 5
                    truth.append(t)
                batches.append(
                    (signals[:, :4].clone(), logits, torch.tensor(np.stack(truth)))
                )
        torch.save(
            tuple(torch.cat(v) for v in zip(*batches, strict=True)),
            out.with_suffix(".tmp.pt"),
        )
        out.with_suffix(".tmp.pt").rename(out)
        print(g, "ready", flush=True)


@torch.inference_mode()
def check():
    prepare()
    head = load(MODELS / "u22.pt").brain.inventory
    new = EvidenceSet()
    new.load_state_dict(read(MODELS / "u90.pt"))
    failures = []
    for g in range(GROUPS):
        x, b, y = read(DATA / f"u91-{g:02d}.pt")
        variants = []
        for scores in [b, new(x, b)]:
            p = scores[:, 2, :]
            count = head.count(p.sigmoid().sort(-1).values).argmax(-1)
            truth = y.sum(1)
            miss = (y & (p <= 0)).any(1)
            wrong = ((p > 0) != y).any(1) | (truth != count)
            variants.append(
                torch.stack(
                    [wrong, (count == 4) & (truth < 4), wrong & (truth == 0), miss], 1
                )
            )
        failures.append(torch.stack(variants, 1))
    errors = torch.cat(failures)
    assert errors.shape == (1200, 2, 4)
    for k in range(5):
        print(k, "errors", errors[k::5, :, 0].sum(0).tolist())
    for k in range(2):
        print("style", k, errors.view(GROUPS, 100, 2, 4)[k::2].sum((0, 1)).tolist())
    a, b = errors.sum(0)
    print("errors, false full, empty errors, missing", a.tolist(), b.tolist())
    print(
        "passed",
        bool(b[0] <= 0.9 * a[0] and b[1] <= a[1] and b[2] <= a[2] and b[3] <= a[3] + 2),
    )


if __name__ == "__main__":
    jobs = {"render": render, "extract": extract, "check": check}
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=list(jobs))
    jobs[p.parse_args().job]()
