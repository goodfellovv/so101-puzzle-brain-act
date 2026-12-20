"""Paired rendering for the first observation. No evaluation data or controller state."""

from pathlib import Path

import mujoco
import numpy as np

from pixel_layout import sample as layout_sample
from pixel_layout import set_cubes
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CUBES

ROOT = Path("data/robust")
C = Path("checkpoints/robust")
N55 = "checkpoints/neural/policy.pt"


def scatter(s, seed, i):
    s.reset("scatter_0")
    p, f, a = layout_sample(seed, i)
    set_cubes(s, p, f, a)
    for k in CUBES:
        s.data.joint(k + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(s.model, s.data)
    return p, f, a


def generate(n=4096):
    from PIL import Image

    ROOT.mkdir(exist_ok=True, parents=True)
    s = PixelSim()
    rig = Rig(s)
    labels = []
    views = np.lib.format.open_memmap(
        ROOT / "start.npy", mode="w+", dtype=np.uint8, shape=(n + 512, 2, 240, 320, 3)
    )
    try:
        # Match the fixed initial joint readings after the simulator settles.
        from pixel_layout import layout

        layout(s, 702281, 0, "яблоко")
        home = s.data.qpos[:6].copy()
        print("home", home, flush=True)
        for i in range(len(views)):
            train = i < n
            seed = 698279 if train else 749841
            scatter(s, seed, i)
            s.data.qpos[:6] = home
            spec = sample(
                seed,
                i,
                mode=(
                    "clean"
                    if i % 20 == 1
                    else "light"
                    if i % 20 == 2
                    else "camera"
                    if i % 20 == 3
                    else "both"
                ),
                scale=(1.1 if train else 1.0),
            )
            rig.apply(spec)
            frames = s.frames()
            for k, name in enumerate(("top", "wrist")):
                views[i, k] = frames[name]
                if i < 4:
                    Image.fromarray(views[i, k]).save(
                        f"outputs/robust/example{i}-{name}.png"
                    )
            labels.append(spec["tilt"])
            if i % 256 == 255 or i < 4:
                print(
                    i + 1,
                    views[i, 0, 116, 302],
                    views[i, 1, 25, 90],
                    np.round(spec["tilt"], 2).tolist(),
                    flush=True,
                )
                np.save(ROOT / "rot.npy", labels)
        views.flush()
    finally:
        s.close()


if __name__ == "__main__":
    generate()
