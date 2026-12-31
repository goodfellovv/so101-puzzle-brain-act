"""Generate MuJoCo observations for two unrelated sets of artwork."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from library_scene import ROOT, LibrarySim, inventory
from pixel_layout import sample, set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from training.neural_priority import SITES

OUT = Path("checkpoints/library")
BASE = Path("checkpoints/closed/visual.pt")
SPLITS = {"train": (625840, 1024), "dev": (158257, 256)}


def prepare():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    OUT.mkdir(exist_ok=True, parents=True)


def frame(s, cam):
    return torch.from_numpy(s.frames([cam])[cam]).permute(2, 0, 1)[None].float() / 255


def setup(s, rig, seed, i, train):
    rng = np.random.default_rng([seed, i, 514])
    count = (i // 2) % 5
    ids = inventory(rng, i % 2, count)
    s.bind(ids)
    s.reset("scatter_0")
    complete = np.zeros(4, dtype=bool)
    p, face, yaw = sample(seed, i)
    if train and rng.random() < 0.32:
        kit = int(count < 2) ^ (i % 2)
        pieces = np.flatnonzero(ids // 4 == kit)
        done = rng.choice(
            pieces, size=rng.integers(1, min(3, len(pieces)) + 1), replace=False
        )
        center = rng.uniform([0.188, -0.09], [0.245, 0.09])
        for j in range(1, 100):
            if np.all(np.abs(np.delete(p, done, 0) - center).max(1) > 0.075):
                break
            p, face, yaw = sample(seed, i + j * 1337)
        p[done] = (
            center
            + np.asarray(CELL_CENTERS)[ids[done] % 4]
            + rng.normal(0, 0.00044, (len(done), 2))
        )
        yaw[done] = rng.normal(0, 0.017, len(done))
        face[done] = rng.integers(6)
        complete[done] = True
    set_cubes(s, p, face, yaw)
    for name in CUBES:
        s.data.joint(name + "_free").qpos[2] = 0.01994
    rig.vary(seed, i, shifted=True, train=train)
    return np.column_stack([p, face, yaw, ids, complete])


@torch.inference_mode()
def collect(split):
    prepare()
    seed, n = SPLITS[split]
    net = load(BASE)
    s = LibrarySim()
    rig = RandomMount(s)
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    images = np.lib.format.open_memmap(
        ROOT / f"{split}.npy", mode="w+", dtype=np.uint8, shape=(n, 2, 3, 160, 160)
    )
    labels = []
    try:
        for i in range(n):
            labels.append(setup(s, rig, seed, i, split == "train"))
            top = frame(s, "top")
            b = net.brain
            grid, color, _ = b.adapt.grid(top, b.adapt.initial())
            clean = b.adapt.sample(top, grid, color)
            top_view = b.view.fuse(clean[:, None].expand(-1, 2, -1, -1, -1))
            wrist = []
            for q in poses:
                s.data.qpos[:6] = q
                mujoco.mj_forward(s.model, s.data)
                wrist.append(frame(s, "wrist"))
            a = net.act
            grid, color, _ = a.adapt.grid(wrist[0], a.adapt.initial())
            pair = torch.stack([a.adapt.sample(x, grid, color) for x in wrist[1:]], 1)
            hand = a.attention.fuse(pair)
            images[i] = (
                (torch.cat([top_view, hand]) * 255).round().clamp(0, 255).byte().numpy()
            )
            if (i + 1) % 128 == 0:
                images.flush()
                np.save(ROOT / f"{split}-labels.npy", labels)
                print(split, seed, i + 1, flush=True)
    finally:
        s.close()


def dataset(split):
    labels = torch.tensor(np.load(ROOT / f"{split}-labels.npy"), dtype=torch.float32)
    raw = torch.from_numpy(np.load(ROOT / f"{split}.npy", mmap_mode="c"))
    if len(labels) != len(raw):
        raise ValueError(f"{split} generation not finished")
    return raw, labels


@torch.inference_mode()
def report():
    prepare()
    net = load(BASE)
    raw, y = dataset("dev")
    for j, m in enumerate([net.brain.view, net.act.attention]):
        errors = []
        for x, t in zip(raw[:, j].split(8), y.split(8), strict=True):
            _, ix, h, _ = m.candidates((x.float() / 255 - 0.55) * 3)
            xy = SITES[ix] + h[:, :, 1:3] * 0.008
            errors.append(
                torch.cdist(
                    t[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist"
                ).amin(-1)
                * 1000
            )
        error = torch.cat(errors)
        for k in range(2):
            sub = error[(y[:, :, 4].long() // 4) == k]
            print(
                ("top", "wrist")[j],
                k,
                len(sub),
                int((sub <= 4).sum()),
                float(sub.median()),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=[*SPLITS, "report"])
    job = p.parse_args().job
    if job == "report":
        report()
    else:
        collect(job)
