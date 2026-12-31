"""Synthetic wrist examples for training and independent development checks."""

import argparse

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from library_scene import ROOT
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare
from training.trio_sources import TrainingSim


def config(test):
    return (
        ("k55", 256, 32, 49280016, 8305706)
        if test
        else ("k53", 768, 48, 63753921, 6378290)
    )


@torch.inference_mode()
def collect(test=False):
    tag, count, block, seed, first = config(test)
    act = load(OUT / "k34.pt").act
    qs = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    images = np.lib.format.open_memmap(
        ROOT / f"{tag}-wrist.npy", mode="w+", shape=(count, 3, 160, 160), dtype=np.uint8
    )
    labels = []
    s = TrainingSim()
    try:
        rig = RandomMount(s)
        for i in range(len(images)):
            if not i % block:
                s.register(0, first + i // block)
            rng = np.random.default_rng([seed, i, 640])
            s.bind(rng.permutation(4))
            s.reset("scatter_0")
            p, f, yaw = sample(seed, i)
            set_cubes(s, p, f, yaw)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            rig.vary(seed, i, shifted=True, train=not test)
            shots = []
            for q in qs:
                s.data.qpos[:6] = q
                mujoco.mj_forward(s.model, s.data)
                shots.append(frame(s, "wrist"))
            grid, white, _ = act.adapt.grid(shots[0], act.adapt.initial())
            pair = torch.stack([act.adapt.sample(x, grid, white) for x in shots[1:]], 1)
            rgb = act.attention.fuse(pair)
            images[i] = (rgb[0] * 255).round().clamp(0, 255).byte().numpy()
            labels.append(np.column_stack([p, f, yaw, -np.ones(4)]))
            if (i + 1) % (2 * block) == 0:
                images.flush()
                np.save(ROOT / f"{tag}-labels.npy", labels)
                print("dev" if test else "train", seed, i + 1, flush=True)
    finally:
        s.close()


def data(test=False):
    tag, count, *_ = config(test)
    x = np.load(ROOT / f"{tag}-wrist.npy", mmap_mode="c")
    y = np.load(ROOT / f"{tag}-labels.npy")
    if len(x) != len(y) or len(y) != count:
        raise ValueError("Incomplete views")
    return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    collect(p.parse_args().dev)
