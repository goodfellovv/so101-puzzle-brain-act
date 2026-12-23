"""Reproduce the visual competition experienced on partially assembled training tables."""

import argparse
import time

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_render import PixelSim
from training.auto_reference import image
from training.closed_data import DATA, OUT, RandomMount, prepare
from training.closed_partial import setup
from training.neural_priority import SITES


@torch.inference_mode()
def collect(worker):
    prepare()
    net = load(OUT / "reliable.pt").act
    s = PixelSim()
    remove_tape(s)
    mount = RandomMount(s)
    q = np.load(DATA / "attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    cache = []
    hook = net.attention.identify.register_forward_pre_hook(
        lambda module, x: cache.append(
            ((x[0] + 1.65) * 85).clamp(0, 255).round().byte()
        )
    )
    rows = []
    start = time.monotonic()
    try:
        # Split within each block of eight so both workers see both optics.
        for j in range(1024):
            i = j % 8 + 8 * (worker + 2 * (j // 8))
            seed = 728413 if i < 1536 else 734691
            p, ids = setup(s, mount, seed, i)
            if i < 1536:
                mount.vary(seed, i, shifted=i % 8 >= 4, train=True)
            rgb = []
            for pose in q:
                s.data.qpos[:6] = pose
                mujoco.mj_forward(s.model, s.data)
                rgb.append(image(s))
            grid, color, _ = net.adapt.grid(rgb[0], net.adapt.initial())
            pair = torch.stack([net.adapt.sample(v, grid, color) for v in rgb[1:]], 1)
            att, ix, h, _ = net.attention(pair)
            xy = SITES[ix] + h[:, :, 1:3] * 0.008
            distance = (
                torch.cdist(
                    torch.tensor(p, dtype=torch.float32)[None],
                    xy,
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                * 1000
            )
            error = torch.linalg.norm(att @ xy - torch.tensor(p), dim=2) * 1000
            active = torch.zeros(4, dtype=torch.bool)
            active[ids] = True
            rows.append(
                (
                    torch.tensor(i),
                    cache.pop()[0],
                    ix[0],
                    h[0],
                    torch.tensor(p, dtype=torch.float32),
                    active,
                    error[0].float(),
                    distance[0].amin(-1),
                )
            )
            if (j + 1) % 128 == 0:
                x = tuple(torch.stack(g) for g in zip(*rows, strict=True))
                torch.save(x, DATA / f"crops-{worker}.pt")
                print(
                    "worker",
                    worker,
                    "scenes",
                    len(x[0]),
                    "s",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        for group, mask in [("train", x[0] < 1536), ("check", x[0] >= 1536)]:
            valid = x[5] & mask[:, None]
            print(
                group,
                "targets",
                int(valid.sum()),
                "missed",
                int((x[6][valid] > 10).sum()),
                "no proposal",
                int((x[7][valid] > 10).sum()),
                flush=True,
            )
    finally:
        s.close()
        hook.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int)
    collect(**vars(p.parse_args()))
