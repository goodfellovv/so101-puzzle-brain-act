"""Measure pick and first regrasp success on fixed, unseen development positions."""

import numpy as np
import torch

from brain_act.free_vision import detect, segmenter
from brain_act.radial import Reach
from brain_act.vla import load
from expert.expert import get_state, set_state
from free_layout import layout
from sim import CUBES, Sim
from training.free_views import OUT
from training.rollin import diagnostics, step
from training.train_brain import TRANSFORMS


@torch.inference_mode()
def check(name="F05"):
    actor = load("checkpoints/VLA2.pt")
    new = torch.load(f"checkpoints/{name}.pt", weights_only=True)
    actor.pick.load_state_dict(new["pick"])
    reach = Reach()
    reach.load_state_dict(new["reach"])
    net = segmenter()
    net.load_state_dict(torch.load("checkpoints/F04.pt", weights_only=True))
    s = Sim(render=False)
    results = []
    try:
        for i in range(10):
            layout(s, 92313, i, "груша")
            saved = get_state(s)
            f = np.load(OUT / f"top{i + 48:03d}.npz")
            poses, ids = detect(net, actor.eyes, f["rgb"])
            for c in range(4):
                set_state(s, saved)
                original = np.stack([s.data.body(n).xpos.copy() for n in CUBES])
                if c not in (ids // 24).tolist():
                    print("missing", i, c)
                    continue
                idx = (ids // 24).tolist().index(c)
                p, a = poses[idx]
                m, x = reach(p, a, actor.eyes.scale.numpy())
                u = actor.pick.predict([m], x)
                step(s, u)
                d, _rot, r, held = diagnostics(s, c)
                drift = max(
                    np.linalg.norm(s.data.body(n).xpos - original[j]) * 1000
                    for j, n in enumerate(CUBES)
                    if j != c
                )
                mode = (i + c) % 3
                if held:
                    step(
                        s,
                        actor.turn.predict(
                            [[2, 1, 0][m], mode], [s.data.qpos[s._joint_qpos][4]]
                        ),
                    )
                    _, _, r2, again = diagnostics(s, c)
                    turn = bool(again and np.array_equal(TRANSFORMS[mode] @ r, r2))
                else:
                    turn = False
                print(
                    i,
                    c,
                    m,
                    mode,
                    held,
                    turn,
                    "drift",
                    round(drift, 2),
                    "x",
                    x[:3].round(2),
                    "held",
                    d.round(2),
                )
                results.append([held, turn, drift < 1])
    finally:
        s.close()
    print("held/turn/undisturbed", np.sum(results, 0), "/40")


if __name__ == "__main__":
    import sys

    check("F09" if "--raised" in sys.argv else "F05")
