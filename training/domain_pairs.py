"""Isolated side regrasp test using only development scenes for starting holds."""

import itertools
import sys

import numpy as np
import torch

from brain_act.hand import hand_pixels
from brain_act.mount import correct
from brain_act.transfer import load
from expert.expert import get_state, set_state
from sim import Sim
from training.domain_probe import DEV, arrange, observe
from training.rollin import diagnostics, step
from training.train_brain import TRANSFORMS, token


@torch.inference_mode()
def run(model):
    actor = load(f"checkpoints/{model}.pt")
    s = Sim(light_render=True)
    total = seen = phase = 0
    try:
        for i in range(2):
            actor.reset()
            arrange(s, DEV, i, "mixed", "груша")
            for _ in range(12):
                u = actor(observe(s, "груша"))
                if u is None:
                    break
                step(s, u)
                if actor.region is not None and not actor.pending:
                    break
            if not diagnostics(s, 0)[3]:
                print(i, "no initial hold")
                continue
            start = get_state(s)
            for a, b in itertools.product(range(3), repeat=2):
                set_state(s, start)
                ok = True
                history = actor.region
                for mode in [a, b]:
                    orientation = diagnostics(s, 0)[2]
                    u = actor.turn.predict([history, mode], [s.data.qpos[4]])
                    step(s, u)
                    _, _, measured, held = diagnostics(s, 0)
                    if not held or not np.array_equal(
                        TRANSFORMS[mode] @ orientation, measured
                    ):
                        ok = False
                        break
                    rgb = correct(s.frames(["wrist"])["wrist"], actor.gain)
                    prediction = int(
                        actor.orientation(hand_pixels(rgb)[None]).argmax(1)
                    )
                    seen += int(prediction == token(measured))
                    q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)
                    flags = torch.cartesian_prod(*[torch.arange(2)] * 4).float()
                    features = torch.cat([q.expand(16, 6), flags], 1)
                    phase += int((actor.gate(features).argmax(1) == 4).all())
                    history = mode + 16
                print(i, a, b, bool(ok))
                total += int(ok)
    finally:
        s.close()
    print(
        "physical pairs", total, "/18, wrist", seen, "/36, holding gate", phase, "/36"
    )
    return total


if __name__ == "__main__":
    if run(sys.argv[1]) < 17:
        raise SystemExit(1)
