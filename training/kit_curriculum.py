"""Concentrate new training-only frames near occlusion by the robot base."""

import numpy as np
import torch

from brain_act.kit import load
from library_scene import ROOT, LibrarySim, inventory
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare
from transfer_layout import disjoint

SEED = 7138509
COUNT = 640


@torch.inference_mode()
def generate():
    prepare()
    net = load(OUT / "k10.pt").brain
    s = LibrarySim()
    rig = RandomMount(s)
    images = np.lib.format.open_memmap(
        ROOT / "occlusion.npy", mode="w+", dtype=np.uint8, shape=(COUNT, 3, 160, 160)
    )
    labels = []
    try:
        for i in range(COUNT):
            rng = np.random.default_rng([SEED, i, 674])
            ids = inventory(rng, i % 2, (i // 2) % 5)
            if i % 7 == 3:
                ids[1] = ids[0]
            s.bind(ids)
            s.reset("scatter_0")
            for j in range(500):
                p, f, yaw = sample(SEED, i + COUNT * j)
                p[0] = rng.uniform([0.0389, -0.126], [0.073, -0.097])
                if disjoint(p, yaw):
                    break
            else:
                raise RuntimeError("no valid training placement")
            set_cubes(s, p, f, yaw)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            rig.vary(SEED, i, shifted=True, train=True)
            top = frame(s, "top")
            grid, color, _ = net.adapt.grid(top, net.adapt.initial())
            clean = net.adapt.sample(top, grid, color)
            rgb = net.view.fuse(clean[:, None].expand(-1, 2, -1, -1, -1))
            images[i] = (rgb[0] * 255).round().clamp(0, 255).byte().numpy()
            labels.append(np.column_stack([p, f, yaw, ids, np.zeros(4)]))
            if (i + 1) % 80 == 0:
                images.flush()
                np.save(ROOT / "occlusion-labels.npy", labels)
                print("training", SEED, i + 1, flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    generate()
