"""Offline assay of four physical releases with the previous outcomes left on the table."""

import sys

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from task import yaw_of
from training.float_data import DATA, OUT
from training.float_dynamics import states
from training.float_teacher import BOUNDS, measure, populate
from training.neural_probe import image
from training.rollin import diagnostics


def cases(m):
    result = [[] for _ in range(4)]
    for c, last, state in states():
        x = torch.cat(
            [
                torch.eye(4)[c].expand(24, -1),
                torch.eye(24),
                torch.eye(4)[last].expand(24, -1),
            ],
            1,
        )
        for rot in m.contact.motor(x).argmax(1).unique().tolist():
            if rot >= 3:
                result[c].append((c * 9 + last * 3 + rot - 3, state))
    return result


def trial(m, s, rig, pool, seed, index, site):
    rng = np.random.default_rng([seed, index])
    layout(s, seed, index, "вишня")
    rig.apply(sample(seed, index))
    ref = m.adapt.encode(image(s.frames(["wrist"])["wrist"]))
    prior = []
    targets = []
    rows = []
    for c, group in enumerate(pool):
        code, state = group[rng.integers(len(group))]
        populate(s, state, c, site)
        for name, value in zip(CUBES, prior):
            s.data.joint(name + "_free").qpos[:] = value
        mujoco.mj_forward(s.model, s.data)
        d, _, r, held = diagnostics(s, c)
        assert held
        face = int(np.argmax(FACE_NORMALS @ r[2]))
        yaw = (code % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
        targets.append((face, yaw))
        raw = image(s.frames(["wrist"])["wrist"])
        inp = m.adapt.correct(raw, ref)[:, :, ::2, ::2]
        shift = m.contact.vision(inp)[1].item()
        z = torch.zeros(1, 6)
        z[0, 0] = shift
        visual = m.wrist(inp)
        q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)[None]
        pred = (
            m.decoder(
                torch.eye(64)[22 + code].expand(10, -1),
                torch.eye(18)[:10],
                z.expand(10, -1),
                visual.expand(10, -1),
                q.expand(10, -1),
                torch.tensor(site, dtype=torch.float32).expand(10, -1),
            )
            .reshape(-1, 6)
            .numpy()[:156]
        )
        for cmd in np.clip(pred, *s.model.actuator_ctrlrange.T):
            s.step(cmd, render=False, telemetry=False)
        prior = [s.data.joint(name + "_free").qpos.copy() for name in CUBES[: c + 1]]
        flags = np.zeros(4)
        for j, t in enumerate(targets):
            ok, stats = measure(s, j, site, *t)
            flags[j] = ok
        rows.append(np.r_[index, site, c, code, d[1], shift, stats, flags])
    return np.stack(rows)


def positions(worker):
    xy = np.stack(
        np.meshgrid(*[np.linspace(*x, n) for x, n in zip(BOUNDS.T, (3, 7))]), -1
    ).reshape(-1, 2)
    for i, point in enumerate(xy):
        for k in range(worker, 16, 2):
            rng = np.random.default_rng([135299, i, k])
            p = point + rng.normal(0, [0.0017, 0.003])
            yield k, np.clip(p, *BOUNDS)


@torch.inference_mode()
def run(worker, paired=False):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = load(OUT / "f26.pt").act
    pool = cases(m)
    print("available", list(map(len, pool)), flush=True)
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    records = []
    name = f"chain{worker}.npy"
    if paired:
        name = f"paired{worker}.npy"
        sites = list(enumerate(np.load(DATA / "pair_sites.npy")[:, worker]))
    else:
        sites = positions(worker)
    try:
        for index, site in sites:
            records.append(
                trial(m, s, rig, pool, 135299 if not paired else 498622, index, site)
            )
            if len(records) % 8 == 0:
                a = np.stack(records)
                print(
                    "chains", len(a), "complete", a[:, -1, -4:].all(1).sum(), flush=True
                )
                np.save(DATA / name, a)
    finally:
        s.close()
    np.save(DATA / name, np.stack(records))


def report():
    x, y = [np.load(DATA / f"chain{i}.npy") for i in [0, 1]]
    data = np.stack([x, y], 1).reshape(21, 16, 4, -1)
    np.save(DATA / "chains.npy", data)
    a = data[:, :, :, -4:].astype(bool)
    done = a[:, :, -1, :].all(-1)
    print("complete", done.sum(), done.size, "by cell", a[:, :, -1, :].sum((0, 1)))
    print("outcomes per location", done.sum(1).reshape(7, 3))
    was = a.diagonal(axis1=2, axis2=3)
    print(
        "initially OK",
        was.sum((0, 1)),
        "lost",
        np.sum(was & ~a[:, :, -1, :], axis=(0, 1)),
        "chains with loss",
        np.sum((was & ~a[:, :, -1, :]).any(-1)),
    )


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        run(int(sys.argv[1]), "--paired" in sys.argv)
