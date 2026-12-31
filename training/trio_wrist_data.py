"""Generate held-out-from-acceptance, multi-material views exclusively for training."""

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


@torch.inference_mode()
def collect():
    act = load(OUT / "k34.pt").act
    qs = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    images = np.lib.format.open_memmap(
        ROOT / "k53-wrist.npy", mode="w+", shape=(768, 3, 160, 160), dtype=np.uint8
    )
    labels = []
    s = TrainingSim()
    seed = 63753921
    try:
        rig = RandomMount(s)
        for i in range(len(images)):
            if not i % 48:
                s.register(0, 6378290 + i // 48)
            rng = np.random.default_rng([seed, i, 640])
            s.bind(rng.permutation(4))
            s.reset("scatter_0")
            p, f, yaw = sample(seed, i)
            set_cubes(s, p, f, yaw)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            rig.vary(seed, i, shifted=True, train=True)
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
            if (i + 1) % 96 == 0:
                images.flush()
                np.save(ROOT / "k53-labels.npy", labels)
                print("train", seed, i + 1, flush=True)
    finally:
        s.close()


def data():
    x = np.load(ROOT / "k53-wrist.npy", mmap_mode="c")
    y = np.load(ROOT / "k53-labels.npy")
    if len(x) != len(y) or len(y) != 768:
        raise ValueError("Incomplete views")
    return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


if __name__ == "__main__":
    prepare()
    collect()
