"""Generate RGB-only development samples. Projected locations are training labels."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from floating_scene import remove_tape
from pixel_layout import set_cubes
from pixel_render import PixelSim
from sim import CUBES
from training.closed_mount import RandomMount
from training.visual_sets import FRUIT

CACHE = Path("data/visual/camera")
SPLITS = {"train": (701231, 640), "validation": (693120, 128)}


def table(rng):
    # All top surfaces must fit inside the image even with shifted cameras.
    while True:
        p = rng.uniform([0.097, -0.095], [0.29, 0.095], (4, 2))
        d = np.linalg.norm(p[None] - p[:, None], axis=-1)
        if (d + np.eye(4)).min() > 0.058 and np.linalg.norm(
            p - [0.0388, 0], axis=1
        ).min() >= 0.096:
            return p


def project(sim, xy):
    cam = sim.model.camera("top")
    x = np.column_stack([xy, np.full(4, 0.03994)])
    xyz = (x - sim.data.cam_xpos[cam.id]) @ sim.data.cam_xmat[cam.id].reshape(3, 3)
    focal = 120.0 / np.tan(np.deg2rad(cam.fovy[0] * 0.5))
    return np.array([160, 120]) + xyz[:, :2] * [focal, -focal] / -xyz[:, 2:]


def generate(seed, count, faces, *, dim=False):
    sim = PixelSim()
    remove_tape(sim)
    sim.reset("scatter_0")
    rig = RandomMount(sim)
    frames = torch.empty(count, 3, 240, 320, dtype=torch.uint8)
    centers, turns = [], []
    try:
        # Even grazing views of other faces must not reveal held-out artwork.
        ids = np.array(
            [
                [sim.model.geom(f"{cube}_face_{i}").id for i in range(6)]
                for cube in CUBES
            ]
        )
        materials = sim.model.geom_matid[ids].copy()
        original = sim.model.geom_rgba[ids].copy()
        for i in range(count):
            face = faces[i % len(faces)]
            sim.model.geom_rgba[ids] = [0.4, 0.4, 0.4, 1]
            if not dim:
                sim.model.geom_rgba[ids[:, face]] = original[:, face]
            sim.model.geom_matid[ids] = -1
            sim.model.geom_matid[ids[:, face]] = materials[:, face]
            rng = np.random.default_rng([seed, i])
            xy = table(rng)
            angle = rng.integers(4, size=4)
            yaw = angle * np.pi / 2 + np.deg2rad(rng.uniform(-2, 2, size=4))
            set_cubes(sim, xy, np.full(4, face), yaw)
            for cube in CUBES:
                sim.data.joint(cube + "_free").qpos[2] = 0.01994
            mujoco.mj_forward(sim.model, sim.data)
            rig.vary(seed, i, shifted=True)
            frames[i] = torch.from_numpy(sim.frames(["top"])["top"]).permute(2, 0, 1)
            centers.append(project(sim, xy))
            turns.append(angle)
            if (i + 1) % 128 == 0:
                print(seed, i + 1, "frames", flush=True)
    finally:
        sim.close()
    return (
        frames,
        torch.tensor(np.array(centers), dtype=torch.float),
        torch.tensor(np.array(turns)),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dim", action="store_true", help="Reproduce the V06 material error"
    )
    dim = parser.parse_args().dim
    directory = CACHE if dim else CACHE / "standard"
    directory.mkdir(parents=True, exist_ok=True)
    for split, (seed, count) in SPLITS.items():
        torch.save(
            generate(seed, count, FRUIT[split], dim=dim), directory / f"{split}.pt"
        )
