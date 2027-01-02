"""U312. Synthetic top-camera training clips. No acceptance or diagnostic images."""

import argparse
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from evaluate import checksum
from floating_scene import remove_tape
from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CUBES, SCENE_PATH
from training.closed_mount import RandomMount
from training.closed_pairs import render

CLIPS = Path("data/unseen/u312")
PAIRS = Path("data/closed/attention.npy")
TRAIN = 3024314
DEV = 7034141


def make(images):
    tree = ET.parse(SCENE_PATH)
    for t in tree.find("asset").findall("texture"):
        if t.get("file"):
            t.attrib.pop("file")
            t.attrib.pop("vflip", None)
            t.attrib.update(builtin="flat", width="128", height="128")
    with TemporaryDirectory() as d:
        local = Path(d)
        (local / "assets").symlink_to((SCENE_PATH.parent / "assets").resolve())
        tree.write(local / "scene.xml", encoding="utf-8")
        env = PixelSim(path=local / "scene.xml")
    remove_tape(env)
    return paint(env, images)


def paint(env, images):
    env._renderer.close()
    model = env.model
    for part, cube in enumerate(CUBES):
        for face in range(6):
            material = model.geom_matid[model.geom(f"{cube}_face_{face}").id]
            tid = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
            adr, n = model.tex_adr[tid], model.tex_nchannel[tid]
            tex = model.tex_data[adr : adr + 128 * 128 * n].reshape(128, 128, n)
            tex[:, :, :3] = images[part, face]
    env._renderer = mujoco.Renderer(model, height=240, width=320)
    return env


def place(env, xy, angle):
    base = env.model.body("base")
    base.pos[:] = [*xy, 0]
    base.quat[:] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    mujoco.mj_setConst(env.model, env.data)
    env.reset("scatter_0")


def setup(env, rig, seed, i):
    rng = np.random.default_rng([seed, i, 5565])
    varied = i % 4 != 3
    shift = rng.uniform(-0.003, 0.003, 2) * varied
    yaw = np.deg2rad(rng.uniform(-0.7, 0.7)) * varied
    place(env, shift, yaw)
    rig.vary(seed, i, shifted=True, train=seed == TRAIN)
    set_cubes(env, *sample(seed, i))
    delta = np.deg2rad(rng.uniform(-1.2, 1.2, 6)) * varied
    env.data.qpos[:6] = np.clip(env.data.qpos[:6] + delta, *env.model.jnt_range[:6].T)
    ref = render(env)
    set_cubes(env, *sample(seed, i + 10000))
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    return ref


def inputs():
    q = np.load(PAIRS)[:, 7:13]
    home = q[0].copy()
    home[5] = 0.32
    d = np.abs(q[:, :5] - home[:5]).max(axis=1)
    ends = np.flatnonzero((d[:-1] >= 0.01) & (d[1:] < 0.01)) + 1
    ends = ends[(ends > 4550) & (np.abs(q[ends, 5] - 0.32) < 0.03)]
    assert len(ends) >= 12
    return q, q[d > 0.25], ends, home


def sample_states(parts, seed, i):
    q, away, ends, home = parts
    rng = np.random.default_rng([seed, i, 87653])
    k = rng.choice(ends)
    middle = away[rng.integers(len(away), size=10)]
    end = q[k - 23 : k + 1]
    rest = home + rng.normal(0, 0.001, 6)
    rest[5] = rng.uniform(0.30, 0.34)
    initial = q[699:714].copy()
    if i % 2:
        initial[:4, 5] = 0.32
    states = np.vstack([initial, middle, end, rest])
    d = np.abs(states[:, :5] - home[:5]).max(1)
    assert d.max() > 0.25 and d[-1] < 0.01
    return states, int(np.flatnonzero(d > 0.05)[-1] + 1)


def capture(seed, g):
    out = CLIPS / f"{seed}-{g:02d}.npz"
    if out.exists():
        return out
    parts = inputs()
    rng = np.random.default_rng([seed, g, 614])
    ink = rng.integers(10, 246, (4, 6, 16, 16, 3), dtype=np.uint8)
    env = make(np.repeat(np.repeat(ink, 8, 2), 8, 3))
    try:
        rig = RandomMount(env)
        frames = []
        labels = []
        for i in range(24 * g, 24 * (g + 1)):
            views = [setup(env, rig, seed, i)]
            states, ready = sample_states(parts, seed, i)
            for pose in states:
                env.data.qpos[:6] = pose
                views.append(render(env))
            frames.append(views)
            labels.append(ready)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, frames=frames, ready=labels)
        tmp.rename(out)
    finally:
        env.close()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", type=int, choices=range(16))
    args = p.parse_args()
    CLIPS.mkdir(exist_ok=True, parents=True)
    distinct = set()
    print("poses", checksum(PAIRS), flush=True)
    for j in range(16):
        if args.group is not None and j != args.group:
            continue
        path = capture(TRAIN if j < 12 else DEV, j % 12)
        with np.load(path) as trace:
            assert trace["frames"].shape == (24, 51, 60, 24, 3)
            assert trace["ready"].min() > 24 and trace["ready"].max() < 50
            for r in trace["frames"][:, 0]:
                distinct.add(hashlib.sha256(r.tobytes()).hexdigest())
        print(j, path, checksum(path), flush=True)
    if args.group is None:
        print("unique", len(distinct), "passed", len(distinct) == 384, flush=True)
