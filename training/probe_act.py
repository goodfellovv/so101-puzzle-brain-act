"""Isolate the 3 transferred ACTs, using separate attainable starting states."""

import numpy as np
import torch

from brain_act.skill_act import SkillACT
from evaluate import released_and_clear
from sim import FACE_NORMALS, FACE_RIGHT
from task import Goal, score, yaw_of
from training.rollin import Sim, diagnostics, initialize, set_state, step
from training.train_brain import TRANSFORMS, adjust_scores


def actors():
    models = [SkillACT(i).double().eval() for i in range(3)]
    for i, net in enumerate(models):
        net.load_state_dict(torch.load(f"checkpoints/H11-{i}.pt", weights_only=True))
    return models


@torch.inference_mode()
def probe():
    pick, turn, place = actors()
    w = adjust_scores(dict(np.load("checkpoints/P06.npz")))
    s = Sim(render=False)
    rng = np.random.default_rng(86401)
    hits = [0] * 3
    for m in range(16):
        c = m % 4
        xy, yaw = initialize(s, m, rng)
        step(
            s,
            pick.predict(
                [m], np.r_[(xy - w["centers"][m]) / 0.0085, yaw / 0.145, 0, 0]
            ),
        )
        ok_pick = diagnostics(s, c)[3]
        f = np.load(f"data/D04{m // 8 * 8}.npz")
        data = {
            (int(a), int(b)): state
            for (i, a, b), state in zip(f["meta"], f["states"])
            if i == m
        }
        set_state(s, data[9, 9])
        mode = m % 3
        old = diagnostics(s, c)[2]
        step(s, turn.predict([m, mode], [s.data.qpos[4]]))
        _, r, rot, ok = diagnostics(s, c)
        ok_turn = ok and (TRANSFORMS[mode] @ old == rot).all() and np.trace(r) > 2.9696
        g, h = np.unravel_index(w["quality"][c].argmax(), (3, 3))
        set_state(s, data[g - 1, 9])
        d, _, R, _ = diagnostics(s, c)
        face = int(np.argmax(FACE_NORMALS @ R[2]))
        desired = (h - 1) * np.pi / 2 + yaw_of(R @ FACE_RIGHT[face])
        a = place.predict([c, int(g), int(h)], [d[1]])
        step(s, a)
        step(s, [a[-1]] * 30)
        status = score(s, Goal(c, face, desired, c))
        ok_place = status["success"] and released_and_clear(s)
        results = list(map(bool, [ok_pick, ok_turn, ok_place]))
        print(m, results, round(status["center_error_mm"], 3))
        for i, v in enumerate(results):
            hits[i] += v
    s.close()
    print("isolated /16", hits)


if __name__ == "__main__":
    probe()
