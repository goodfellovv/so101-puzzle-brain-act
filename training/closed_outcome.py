"""Training only. Measure action proposals with common attention and held states."""

import argparse
import time

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_render import PixelSim
from sim import CELL_CENTERS, CUBES
from training.auto_reference import image, scene
from training.closed_data import DATA, OUT, RandomMount, prepare
from training.closed_order import distribution
from training.float_teacher import BOUNDS, measure, populate
from training.rollin import diagnostics
from training.train_brain import BASES, Z


def setup(s, data, rng, c, site, code, face, mask, index):
    m = data["meta"]
    candidates = np.where(
        (m[:, 0] % 4 == c)
        & (np.where(m[:, 2] == 9, m[:, 1], m[:, 2]) == code // 3 % 3 - 1)
    )[0]
    state = data["states"][candidates[index % len(candidates)]]
    populate(s, state, c, site)
    _, _, r, held = diagnostics(s, c)
    assert held
    body = s.data.body(CUBES[c])
    base = body.xmat.reshape(3, 3) @ r.T
    rel = np.linalg.matrix_power(Z, 1 - code % 3) @ BASES[face].T
    joint = s.data.joint(CUBES[c] + "_free")
    mujoco.mju_mat2Quat(joint.qpos[3:], (base @ rel).ravel())
    joint.qpos[:3] += base[:, 1] * rng.normal(0, 0.00048)
    for j in range(4):
        if j == c:
            continue
        q = s.data.joint(CUBES[j] + "_free").qpos
        q[:2] = [0.5, 0.09 * j]
        if mask & (1 << j):
            q[:2] = (
                site
                + CELL_CENTERS[j]
                + (0.48 * np.sign(CELL_CENTERS[j]) + rng.normal(0, 0.34, 2)) * 0.001
            )
            angle = rng.normal(0, 0.006)
            q[3:] = [np.cos(angle), 0, 0, np.sin(angle)]
    mujoco.mj_forward(s.model, s.data)
    return diagnostics(s, c)[0][1]


def proposal(m, code, site, shift, keys):
    a = torch.eye(10)[[5 + code % 3]]
    b = torch.eye(10)[[2 + code // 3 % 3]]
    z = torch.zeros(1, 3)
    cell = torch.eye(4)[[code // 9]]
    location = torch.tensor(site[None], dtype=torch.float32)
    latent = m.condition(a, b, torch.zeros(1, 6), z, z, shift, location, cell)
    return m.decoder.queries(latent).view(-1, 6)[keys].numpy()


@torch.inference_mode()
def run(worker, weights, heldout=False, count=None):
    prepare()
    count = count or (16 if heldout else 32)
    seed = 448691 if heldout else 593771
    archive = np.load("data/D048.npz" if heldout else "data/D040.npz")
    models = {name: load(OUT / f"{name}.pt").act for name in weights}
    base = models[weights[0]]
    keys = torch.tensor(np.load(DATA / "attention.npy")[-130:, 0]).long()
    assert len(torch.unique(keys)) == 115
    codes = np.unique(distribution(np.load(DATA / "order.npy")))
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    rows = []
    label = "check" if heldout else "learn"
    path = DATA / ("landing-" + label + "-" + "-".join(weights) + f"-{worker}.npy")
    start = time.monotonic()
    try:
        for i in range(worker, count * len(codes), 2):
            idx, k = divmod(i, len(codes))
            code = int(codes[k])
            rng = np.random.default_rng([seed, i])
            c = code // 9
            site = rng.uniform(*BOUNDS)
            face = int(rng.integers(6))
            mask = (idx % 8) % (1 << c) + (idx % 8 // (1 << c) << (c + 1))
            scene(s, rig, seed, i)
            rig.vary(seed, i, shifted=idx % 2 == 0, train=not heldout)
            grid, white, _ = base.adapt.grid(image(s), base.adapt.initial())
            row = [i, code, mask, *site]
            for j, m in enumerate(models.values()):
                actual = setup(
                    s,
                    archive,
                    np.random.default_rng([seed, i, 8]),
                    c,
                    site,
                    code,
                    face,
                    mask,
                    (idx // 2 + idx) % 4,
                )
                if j == 0:
                    rgb = base.adapt.sample(image(s), grid[:, ::2, ::2], white)
                    shift = base.contact.vision(rgb)[1]
                    row.extend([actual, shift.item()])
                motions = proposal(m, code, site, shift, keys)
                for u in np.clip(motions, *s.model.actuator_ctrlrange.T):
                    s.step(u, render=False, telemetry=False)
                for _ in range(12):
                    s.advance(telemetry=False)
                ok, stats = measure(s, c, site, face, 0)
                safe = all(
                    measure(s, jj, site, 0, 0)[0] for jj in range(4) if mask & (1 << jj)
                )
                row.extend([*stats, int(ok), int(safe), int(safe and ok)])
            rows.append(row)
            if len(rows) % 16 == 0 or i + 2 >= len(codes) * count:
                a = np.array(rows)
                np.save(path, a)
                print(
                    "worker",
                    worker,
                    "n",
                    len(a),
                    "hits",
                    a[:, 12::6].sum(0),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    finally:
        s.close()


def report(weights, heldout=False):
    label = "check" if heldout else "learn"
    a = np.vstack(
        [
            np.load(DATA / ("landing-" + label + "-" + "-".join(weights) + f"-{k}.npy"))
            for k in range(2)
        ]
    )
    a = a[a[:, 0].argsort()]
    assert np.array_equal(a[:, 0], np.arange(len(a)))
    for k, name in enumerate(weights):
        dist = np.linalg.norm(a[:, 7 + 6 * k : 9 + 6 * k], axis=1)
        print(
            name,
            len(a),
            "wins",
            a[:, 12 + 6 * k].sum(),
            "own",
            a[:, 10 + 6 * k].sum(),
            "p50/90/95 mm",
            np.percentile(dist, [50, 90, 95]).round(3),
        )
        for code in np.unique(a[:, 1]).astype(int):
            x = a[a[:, 1] == code]
            d = x[:, 7 + 6 * k : 9 + 6 * k]
            print(
                "mode",
                code,
                "wins",
                int(x[:, 12 + 6 * k].sum()),
                "median",
                np.median(d, 0).round(3),
                "p90",
                round(np.percentile(np.linalg.norm(d, axis=1), 90), 3),
            )
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", nargs="+")
    p.add_argument("--worker", type=int)
    p.add_argument("--heldout", action="store_true")
    p.add_argument("--count", type=int)
    arg = p.parse_args()
    if arg.worker is None:
        report(arg.weights, arg.heldout)
    else:
        run(**vars(arg))
