"""Generate and validate alternate approach *training labels*. Never imported by evaluation."""

import mujoco
import numpy as np

from expert.expert import AssemblyExpert
from pixel_layout import sample, set_cubes
from sim import CUBES, Sim
from task import Goal
from training.fit_motors import joint_labels
from training.free_grasp import MODES, raised_pick
from training.pixel_data import VIEWS
from training.rollin import diagnostics, step


def labels(e, mode, r, b):
    a = raised_pick(e, mode, r, 0.0, b, True)
    if a is None:
        return
    if mode == 3:
        up = e.ik(
            np.r_[e.pivot + [0.205, 0.0], 0.095],
            None,
            a[90, -1],
            pitch=np.pi / 2 - 0.16,
            roll=a[90, 4],
        )
        hover = e.ik(
            np.r_[e.pivot + [r, 0.0], 0.092],
            None,
            a[90, -1],
            pitch=np.pi / 2 - 0.27,
            roll=a[90, 4],
        )
        if up is None or hover is None:
            return
        a[91:112] = joint_labels(a[90], (up, 10), (a[111], 11))
        a[69:101] = joint_labels(a[68], (hover, 23), (a[100], 9))
    return a[:145]


def alternate(mode, b):
    return b + np.pi / 2 if mode == 0 or b < 0 else b - np.pi / 2


def test(s, p, f, a, c, swapped):
    s.reset("scatter_0")
    set_cubes(s, p, f, a)
    mujoco.mj_step(s.model, s.data, nstep=100)
    s.data.qpos[:6] = VIEWS[1]
    s.data.qvel[:6] = 0
    s.data.ctrl[:6] = VIEWS[1]
    mujoco.mj_forward(s.model, s.data)
    e = AssemblyExpert(s, Goal(c, 0, 0, c))
    v = p[c] - e.pivot
    r = np.linalg.norm(v)
    theta = np.arctan2(v[1], v[0])
    b = (a[c] - theta + np.pi / 4) % (np.pi / 2) - np.pi / 4
    mode = 0 if r < 0.145 else 2 if r <= 0.229 else 3
    if swapped:
        b = alternate(mode, b)
    y = labels(e, mode, r, b)
    if y is None:
        return mode, -1
    # Match the radial augmentation used by the demonstration archive.
    center = np.mean(MODES[mode][:2])
    slope = (
        raised_pick(e, mode, center, 1.0, 0.0, True)[:145]
        - raised_pick(e, mode, center, 0.0, 0.0, True)[:145]
    )
    y += theta * slope
    y[:30] = joint_labels(VIEWS[1], (y[29], 30))
    step(s, y)
    _, _, _, held = diagnostics(s, c)
    shift = max(
        np.linalg.norm(s.data.body(name).xpos[:2] - p[j])
        for j, name in enumerate(CUBES)
        if j != c
    )
    return mode, int(held and shift < 0.002)


def run():
    env = Sim(render=False, light_render=True)
    out = []
    try:
        for i in range(5000):
            p, f, a = sample(536715, i)
            c = i % 4
            d = min(np.linalg.norm(q - p[c]) for j, q in enumerate(p) if j != c)
            if len(out) < 96 and d > 0.075:
                continue
            k, u = test(env, p, f, a, c, False)
            _, v = test(env, p, f, a, c, True)
            out.append((k, u, v))
            if len(out) % 36 == 0:
                print("n", len(out), flush=True)
            if len(out) == 144:
                break
    finally:
        env.close()
    out = np.asarray(out)
    for k in [0, 2, 3]:
        _, x, y = out[out[:, 0] == k].T
        print(
            "mode",
            k,
            "n",
            len(x),
            "valid",
            int((y >= 0).sum()),
            "base",
            int((x == 1).sum()),
            "alternate",
            int((y == 1).sum()),
            "added",
            int(((x == 0) & (y == 1)).sum()),
            flush=True,
        )


if __name__ == "__main__":
    run()
