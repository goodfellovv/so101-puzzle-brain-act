"""Generate training-only off-policy starts with the current chunk models."""

import numpy as np

from brain_act.chunks import decode
from expert.expert import get_state, set_state
from expert.kinematics import has_grasp
from sim import CUBES, Sim
from task import cell_xy, prepare_cube


def diagnostics(s, c):
    cube = s.data.body(CUBES[c])
    site = s.data.site("gripperframe")
    R = site.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
    d = (cube.xpos - site.xpos) @ R * 1000
    rot = R.T @ cube.xmat.reshape(3, 3)
    r = rot @ rot.round().T
    return d, r, rot.round(), has_grasp(s, cube) and cube.xpos[2] > 0.05


def initialize(s, m, rng):
    k, c = divmod(m, 4)
    s.reset(f"scatter_{k}")
    for j in range(c):
        q = s.data.joint(CUBES[j] + "_free").qpos
        q[:2] = cell_xy(s, j)
        q[3:] = [1, 0, 0, 0]
    cube = s.data.body(CUBES[c])
    xy = cube.xpos[:2] + rng.uniform(-0.008, 0.008, 2)
    s.data.joint(CUBES[c] + "_free").qpos[:2] = xy
    yaw = rng.uniform(-0.14, 0.14)
    assert prepare_cube(s, cube, 0, yaw)
    return xy, yaw


def step(s, a):
    low, high = s.model.actuator_ctrlrange.T
    for cmd in np.clip(a, low, high):
        s.step(cmd, render=False)


def gather(s, w, start=0, end=16, version="roll"):
    rng = np.random.default_rng([82303 if version == "roll" else 82404, start])
    rows = []
    for m in range(start, end):
        c = m % 4
        xy, yaw = initialize(s, m, rng)
        step(
            s, decode(w["pick"][m], np.r_[(xy - w["centers"][m]) / 0.0085, yaw / 0.145])
        )
        state = get_state(s)
        d, r, R, ok = diagnostics(s, c)
        if not ok:
            print(m, "failed pickup")
            continue
        rows.append((m, 9, 9, state))
        print(m, "pick", d.round(2), r[:, 2].round(3))
        for mode in [-1, 0, 1]:
            set_state(s, state)
            for i, g in enumerate([mode, (mode + m + 1) % 3 - 1]):
                old = diagnostics(s, c)[2]
                from brain_act.chunks import turn

                a = (
                    turn(w, m, 9 if not i else mode, s.data.qpos[4], g)
                    if "flip0" in w
                    else decode(w["turn_" + str(g)], [s.data.qpos[4]])
                )
                step(s, a)
                d, r, R, ok = diagnostics(s, c)
                # Compare the measured change with the demonstrated rotation.
                T = np.array(
                    [
                        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                        [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
                        [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
                    ]
                )[g + 1]
                ok = bool(ok and (T @ old == R).all() and np.trace(r) > 2.9696)
                print(m, i, mode, g, ok, d.round(2), r[:, 2].round(3))
                if not ok:
                    break
                rows.append((m, mode, g if i else 9, get_state(s)))
        np.savez(
            f"data/{version}{start}.npz",
            meta=[x[:3] for x in rows],
            states=[x[3] for x in rows],
        )


if __name__ == "__main__":
    import sys

    s = Sim(render=False)
    version = sys.argv[3] if len(sys.argv) > 3 else "roll"
    checkpoint = "M02-all" if version == "roll" else version
    gather(
        s,
        dict(np.load(f"checkpoints/{checkpoint}.npz")),
        int(sys.argv[1]),
        int(sys.argv[2]),
        version,
    )
    s.close()
