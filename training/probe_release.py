"""Held-out interaction probe using measured wrist RGB for the final skill."""

import numpy as np

from brain_act.chunks import decode, release, turn
from brain_act.vision import wrist_features
from evaluate import released_and_clear
from sim import FACE_NORMALS, FACE_RIGHT
from task import Goal, score, yaw_of
from training.rollin import Sim, diagnostics, initialize, step


def probe(w, s):
    wins = 0
    rng = np.random.default_rng(82606)
    for i in range(32):
        m = i % 16
        c = m % 4
        xy, yaw = initialize(s, m, rng)
        step(
            s, decode(w["pick"][m], np.r_[(xy - w["centers"][m]) / 0.0085, yaw / 0.145])
        )
        modes = np.argwhere(w["quality"][c] > -0.8) - 1
        g, h = modes[i // 4 % len(modes)]
        step(s, turn(w, m, 9, s.data.qpos[4], g))
        d, _r, R, ok = diagnostics(s, c)
        face = int(np.argmax(FACE_NORMALS @ R[2]))
        desired = h * np.pi / 2 + yaw_of(R @ FACE_RIGHT[face])
        rgb = s.frames(["wrist"])["wrist"]
        pose = wrist_features(rgb, w["priors"][g + 17], w["wrist_projection"])
        a = release(w, c, g, pose, h)
        step(s, a)
        step(s, [a[-1]] * 30)
        status = score(s, Goal(c, face, desired, c))
        earlier = all(score(s, Goal(j, 0, 0, j))["success"] for j in range(c))
        won = bool(ok and status["success"] and earlier and released_and_clear(s))
        wins += int(won)
        print(
            i,
            m,
            g,
            h,
            won,
            "earlier",
            earlier,
            "lateral",
            round(d[1], 3),
            round(pose[1], 3),
            "mm",
            round(status["center_error_mm"], 3),
            "yaw",
            round(status["yaw_error_deg"], 2),
        )
    print("wins", wins, "/32")


if __name__ == "__main__":
    s = Sim()
    probe(dict(np.load("checkpoints/P06.npz")), s)
    s.close()
