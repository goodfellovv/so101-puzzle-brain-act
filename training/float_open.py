"""Offline selection of release demonstrations by paired forks of the same hand state."""

import sys

import numpy as np

from expert.expert import get_state, set_state
from floating_scene import remove_tape
from sim import FACE_NORMALS, FACE_RIGHT, Sim
from task import yaw_of
from training.float_calibration import features
from training.float_data import DATA
from training.float_dynamics import states
from training.float_teacher import BOUNDS, Demonstrations, demos, measure
from training.float_workspace import edge_basis, neighbors
from training.rollin import diagnostics


def patterns():
    return [(0.285, 0.022)] + [
        (base, step)
        for base in (0.246, 0.271, 0.292, 0.315)
        for step in (0.010, 0.018, 0.032, 0.048)
    ]


def opening(cmd, mode):
    if mode:
        start, step = patterns()[mode]
        cmd[..., 92:102, 5] = start + np.arange(10) * step
    return cmd


def collect(group):
    target = np.load(DATA / "decisions37.npy")
    pool = [target[(target[:, 0] == i) & (target[:, -1] == 1)] for i in range(3)]
    code = 32
    cases = [s for j, last, s in states() if j * 9 + last * 3 == (code // 3) * 3]
    s = Sim(render=False, light_render=True)
    solver = Demonstrations()
    remove_tape(s)
    version = demos()[code]
    coef = np.load(DATA / "revised.npy")[code]
    extra = np.load(DATA / "edge_labels.npy")[code]
    gap = np.load(DATA / "gap.npy")[code]
    records = []
    try:
        for i in range(96):
            rng = np.random.default_rng([954725, group, i])
            xy = rng.uniform(*BOUNDS)
            state = cases[i % len(cases)]
            prev = np.stack([z[rng.integers(len(z)), 10:13] for z in pool])
            prev[:, 2] = np.deg2rad(prev[:, 2]) * rng.choice([-1, 1], 3)
            neighbors(s, state, 3, xy, prev)
            d, _, r, held = diagnostics(s, 3)
            assert held
            shift = d[1] + rng.normal(0, 0.27)
            face = int(np.argmax(FACE_NORMALS @ r[2]))
            yaw = (code % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
            bias = features(xy[None], np.array([shift])) @ coef
            bias += (edge_basis(xy[None]) @ extra) * (
                0.08 + 0.92 * (xy[1] / BOUNDS[1, 1]) ** 2
            )
            base = version[0] + shift * version[1]
            cmd = solver.targets(base[None], xy + (bias + gap) / 1000)[0]
            for a in np.clip(cmd[:92], *s.model.actuator_ctrlrange.T):
                s.step(a, render=False, telemetry=False)
            ready = get_state(s)
            for k, setting in enumerate(patterns()):
                set_state(s, ready)
                proposal = opening(cmd.copy(), k)
                for a in np.clip(proposal[92:117], *s.model.actuator_ctrlrange.T):
                    s.step(a, render=False, telemetry=False)
                hit, stats = measure(s, 3, xy, face, yaw)
                good = all(measure(s, j, xy, 0, 0)[0] for j in range(3))
                records.append(
                    np.r_[
                        code,
                        i,
                        k,
                        *xy,
                        *setting,
                        shift,
                        *stats,
                        hit,
                        good,
                        hit and good,
                    ]
                )
            if (i + 1) % 16 == 0:
                np.save(DATA / f"opening{group}.npy", np.stack(records))
                print("trials", len(records), flush=True)
    finally:
        s.close()


def report():
    best = 0
    for group in range(2):
        x = np.load(DATA / f"opening{group}.npy").reshape(96, -1, 14)
        count = x[:, :, -1].sum(0)
        yaw = (x[:, :, 10] > 5).sum(0)
        error = np.maximum(np.linalg.norm(x[:, :, 8:10], axis=-1) / 2, x[:, :, 10] / 5)
        if not group:
            best = int(
                np.argmax(count - 0.09 * yaw - 0.4 * np.minimum(error, 2).mean(0))
            )
        print(
            group,
            "base,selected",
            count[[0, best]],
            "angular failures",
            yaw[[0, best]],
            "index",
            best,
            "setting",
            patterns()[best],
            flush=True,
        )
        if not group:
            print("training counts", count.astype(int), flush=True)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        collect(int(sys.argv[1]))
