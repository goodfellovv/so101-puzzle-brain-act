"""K66, supervised top images near the physical tolerances. Training only."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.kit import load
from library_scene import ROOT
from pixel_layout import set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare
from trio_scene import TrioSim

SPLITS = {"train": (19601873, 1296), "dev": (73841123, 360)}


def sample(brain, sim, rig, split, i, *, seed=None):
    if seed is None:
        seed = SPLITS[split][0]
    rng = np.random.default_rng([seed, i])
    kit, face = divmod(i % 18, 6)
    site = rng.uniform([0.188, -0.09], [0.245, 0.09])
    # Good center, good edge, bad edge, bad rotation, absent.
    state = rng.choice(5, 4, p=[0.13, 0.31, 0.29, 0.13, 0.14])
    radius = rng.uniform(0, 0.00115, 4)
    for code, a, b in [(1, 0.00115, 0.002), (2, 0.002, 0.004)]:
        radius[state == code] = rng.uniform(a, b, (state == code).sum())
    yaw = rng.uniform(-0.070, 0.070, 4)
    k = (state == 3).sum()
    yaw[state == 3] = rng.choice([-1, 1], k) * np.deg2rad(rng.uniform(5.01, 24, k))
    angle = rng.uniform(-np.pi, np.pi, 4)
    p = (
        site
        + np.asarray(CELL_CENTERS)
        + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    )
    p[state == 4] = [0.45, 0.32]
    order = rng.permutation(4)
    sim.bind(order + kit * 4)
    set_cubes(sim, p[order], np.full(4, face), yaw[order])
    for name in CUBES:
        sim.data.joint(name + "_free").qpos[2] = 0.01994
    rig.vary(seed, i, shifted=True, train=split == "train")
    rgb = frame(sim, "top")
    grid, white, _ = brain.adapt.grid(rgb, brain.adapt.initial())
    window = brain.board.window(torch.tensor(site).float()[None]).unflatten(
        1, (96, 24, 2)
    )
    points = F.grid_sample(grid.permute(0, 3, 1, 2), window, align_corners=False)
    image = brain.adapt.sample(rgb, points.permute(0, 2, 3, 1), white)
    return image[0].unflatten(1, (4, 24)).transpose(0, 1), state


@torch.inference_mode()
def collect():
    brain = load(OUT / "k62.pt").brain
    sim = TrioSim()
    try:
        sim.reset("scatter_0")
        rig = RandomMount(sim)
        for split, (seed, size) in SPLITS.items():
            cells, states = [], []
            for i in range(size):
                rgb, ids = sample(brain, sim, rig, split, i)
                cells.append(rgb)
                states.append(ids)
                if (i + 1) % 180 == 0:
                    print(split, seed, i + 1, flush=True)
            data = torch.stack(cells), torch.tensor(np.asarray(states))
            torch.save(data, ROOT / f"k66-{split}.pt")
            print(split, np.bincount(np.concatenate(states)), flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    prepare()
    collect()
