"""Generate paired home and moving top observations from training-only states."""

from pathlib import Path

import mujoco
import numpy as np

from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from training.closed_mount import RandomMount
from training.robust_data import scatter

DATA = Path("data/closed")


def render(s):
    mujoco.mj_forward(s.model, s.data)
    return s.frames(["top"])["top"][1::4, 1:97:4].copy()


def generate():
    paths = [
        p
        for name in [
            "feedback-pick-705884",
            "feedback-flip-711345",
            "recovery-drop-666591",
        ]
        for p in sorted((Path("outputs/closed") / name).glob("*.npy"))
    ]
    joint = np.concatenate([np.load(p)[:, :6] for p in paths])
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    observations = []
    try:
        layout(s, 302417, 0, "яблоко")
        home = s.data.qpos[:6].copy()
        moving = joint[np.abs(joint[:, :5] - home[:5]).max(1) > 0.25]
        for i in range(2048):
            seed = 302417 if i < 1536 else 413777
            rng = np.random.default_rng([seed, i])
            scatter(s, seed, i)
            s.data.qpos[:6] = home + rng.normal(0, 0.004, 6)
            rig.vary(seed, i, shifted=i % 5 != 0, train=i < 1536)
            ref = render(s)
            scatter(s, seed, i + 10000)
            q = home.copy()
            if i % 2 == 0:
                q[:5] += rng.normal(0, 0.006, 5)
                q[5] = rng.uniform(0.24, 0.42)
            else:
                q = moving[rng.integers(len(moving))].copy()
                if i % 4 == 1:
                    q[0] = rng.uniform(-1.9, 1.9)
                    q[1:4] += rng.normal(0, 0.10, 3)
                q += rng.normal(0, 0.016, 6)
            s.data.qpos[:6] = q
            view = render(s)
            observations.append((ref, view))
            if (i + 1) % 512 == 0:
                print("views", i + 1, flush=True)
                np.save(DATA / "pairs.npy", np.array(observations))
    finally:
        s.close()


if __name__ == "__main__":
    generate()
