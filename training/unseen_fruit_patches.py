"""U266. Independent static MuJoCo camera test on six original fruit prints."""

import hashlib
from pathlib import Path

import mujoco
import numpy as np

from floating_scene import remove_tape
from pixel_layout import set_cubes
from pixel_render import PixelSim
from sim import CUBES
from training.closed_mount import RandomMount
from training.unseen_two_sides import ATT, example
from training.unseen_vacant_scene import vacant

OUT = Path("outputs/unseen/u266")
SEED = 78139456


def fruit(i):
    f = i // 4 % 6
    ready = int(i // 24 % 2)
    if ready:
        c, site, p, _, yaw = example(SEED, i)
    else:
        _, site, p, _, yaw, _, c, _ = vacant(SEED, i)
    faces = np.full(4, f)
    if not ready and i // 48 % 2:
        faces[c] = (f + 1 + i // 96) % 6
    return c, f, site, p, faces, yaw, ready


def render(env, rig, i):
    c, f, site, p, faces, yaw, ready = fruit(i)
    env.reset("scatter_0")
    rig.vary(SEED, i)
    set_cubes(env, p, faces, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    frames = []
    for j in (698, 725, 752):
        env.data.qpos[:6] = ATT[j, 7:13]
        mujoco.mj_forward(env.model, env.data)
        frames.append(env.frames(["wrist"])["wrist"].copy())
    return np.stack(frames), np.r_[c, f, site, ready]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    env = PixelSim()
    try:
        remove_tape(env)
        rig = RandomMount(env)
        for group in range(32):
            path = OUT / f"{group:02}.npz"
            if not path.exists():
                cases = [render(env, rig, group * 12 + j) for j in range(12)]
                rgb, targets = zip(*cases, strict=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, rgb=rgb, targets=targets)
                tmp.rename(path)
            with path.open("rb") as stream:
                print(
                    group, hashlib.file_digest(stream, "sha256").hexdigest(), flush=True
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
