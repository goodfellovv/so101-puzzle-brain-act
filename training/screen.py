"""Offline empirical return estimates for the motor modes on DAgger training holds."""

import numpy as np

from brain_act.chunks import release
from evaluate import released_and_clear
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from task import Goal, cell_xy, score, yaw_of
from training.rollin import Sim, diagnostics, set_state, step


def screen(s, w):
    rng = np.random.default_rng(82909)
    results = []
    for part in (0, 8):
        f = np.load(f"data/D04{part}.npz")
        for (m, a, b), state in zip(f["meta"], f["states"]):
            g = b if b != 9 else a
            if g == 9:
                continue
            c = m % 4
            for h in range(-1, 2):
                if len(results) >= 220:
                    np.savez("data/returns.npz", results=results)
                    return
                if w["quality"][c, g + 1, h + 1] < -1:
                    continue
                set_state(s, state)
                for i in range(c):
                    outward = np.array([1 if i % 2 else -1, 1 if i < 2 else -1])
                    cube = s.data.joint(CUBES[i] + "_free")
                    cube.qpos[:2] = cell_xy(s, i) + outward * rng.uniform(
                        -0.0001, 0.001, 2
                    )
                    cube.qpos[3:] = [1, 0, 0, 0]
                    cube.qvel[:] = 0
                d, _r, R, ok = diagnostics(s, c)
                face = int(np.argmax(FACE_NORMALS @ R[2]))
                desired = h * np.pi / 2 + yaw_of(R @ FACE_RIGHT[face])
                # Simulated measurement noise for training only
                d[1] += rng.normal(0, 0.045)
                step(s, release(w, c, g, d, h))
                status = score(s, Goal(c, face, desired, c))
                earlier = all(score(s, Goal(j, 0, 0, j))["success"] for j in range(c))
                won = bool(
                    ok and status["success"] and earlier and released_and_clear(s)
                )
                results.append(
                    [c, g, h, won, status["center_error_mm"], status["yaw_error_deg"]]
                )
                print(
                    c,
                    g,
                    h,
                    won,
                    "earlier",
                    earlier,
                    round(d[1], 3),
                    round(status["center_error_mm"], 3),
                    round(status["yaw_error_deg"], 2),
                )
        np.savez("data/returns.npz", results=results)


if __name__ == "__main__":
    s = Sim(render=False)
    screen(s, dict(np.load("checkpoints/P06.npz")))
    s.close()
