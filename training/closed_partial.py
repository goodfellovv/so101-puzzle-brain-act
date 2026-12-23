"""Development only. Test wrist attention with some pieces in the finished pose."""

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from sim import CELL_CENTERS, CUBES
from training.auto_reference import image
from training.closed_data import DATA, OUT, RandomMount, prepare
from training.float_teacher import BOUNDS
from training.neural_partial import attention


def setup(s, mount, seed, i):
    k = i % 4
    rng = np.random.default_rng([seed, i, 41])
    site = rng.uniform(*BOUNDS)
    ids = rng.permutation(4)
    for j in range(500):
        p, f, a = sample(seed, i * 500 + j)
        if k == 0 or abs(p[ids[k:]] - site).max(1).min() > 0.072:
            break
    done = ids[:k]
    p[done] = site + np.asarray(CELL_CENTERS)[done] + rng.normal(0, 0.00048, (k, 2))
    a[done] = rng.normal(0, 0.011, k)
    f[done] = (i // 4) % 6
    s.reset("scatter_0")
    set_cubes(s, p, f, a)
    for name in CUBES:
        s.data.joint(name + "_free").qpos[2] = 0.01994
    mount.vary(seed, i, shifted=i % 8 >= 4)
    return p, ids[k:]


@torch.inference_mode()
def run(seed=842619, compare=False):
    prepare()
    net = load(OUT / "reliable.pt").act
    s = PixelSim()
    remove_tape(s)
    mount = RandomMount(s)
    q = np.load(DATA / "attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    models = {"reliable": net.attention}
    if compare:
        models["focus"] = load(OUT / "focus.pt").act.attention
    results = {name: [] for name in models}
    try:
        for i in range(512):
            p, ids = setup(s, mount, seed, i)
            rgb = []
            for pose in q:
                s.data.qpos[:6] = pose
                mujoco.mj_forward(s.model, s.data)
                rgb.append(image(s))
            grid, color, _ = net.adapt.grid(rgb[0], net.adapt.initial())
            pair = torch.stack([net.adapt.sample(v, grid, color) for v in rgb[1:]], 1)
            for name, m in models.items():
                _, _, x = attention(m, pair)
                d = np.linalg.norm(x[0].numpy() - p, axis=1) * 1000
                results[name].extend([[i, i % 4, i % 8 >= 4, j, d[j]] for j in ids])
            if (i + 1) % 64 == 0:
                print(
                    i + 1,
                    "scenes",
                    len(results["reliable"]),
                    "unfinished pieces",
                    flush=True,
                )
    finally:
        s.close()
    for name, rows in results.items():
        print(name)
        describe(np.asarray(rows))


def describe(r):
    for k in (0, 1, 2, 3, None):
        a = r[r[:, 1] == k] if k is not None else r
        print(
            "finished",
            k,
            "outside 10mm",
            int((a[:, -1] > 10).sum()),
            "of",
            len(a),
            "percentiles 50/95/99",
            np.percentile(a[:, -1], [50, 95, 99]).round(3),
        )
    for k in (False, True):
        a = r[r[:, 2] == k]
        print("translated", k, "outside 10mm", int((a[:, -1] > 10).sum()), "of", len(a))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=842619)
    parser.add_argument("--compare", action="store_true")
    run(**vars(parser.parse_args()))
