"""Measure the first autonomous decision and physical relocation in six cluttered scenes."""

import numpy as np
import torch

from brain_act.neural import EVENTS, initial, load, text_input
from neural_trial import control_tick
from pixel_layout import layout
from pixel_render import PixelSim
from sim import CUBES
from task import COMMANDS, top_face
from training.neural_destinations import SPOTS
from training.neural_park import scenes
from training.neural_readout import C


@torch.inference_mode()
def run(weights="relocate.pt"):
    torch.backends.nnpack.set_flags(False)
    net = load(C + weights)
    env = PixelSim()
    seed = 873178
    n = 0
    try:
        for idx, (i, p, f, _, _, _) in enumerate(scenes(seed)):
            fruit = list(COMMANDS)[idx]
            layout(env, seed, i, fruit)
            state = initial()
            cmd = text_input(COMMANDS[fruit])
            bounds = env.model.actuator_ctrlrange[env._actuators].T
            for tick in range(470):
                state, (_, _, _, event, goal, _, _) = control_tick(
                    env, net, cmd, state, bounds
                )
                name = EVENTS[event.item()]
                if tick == 0:
                    obj, _, _, dst = [
                        int(a.argmax()) for a in goal.split([4, 6, 4, 8], 1)
                    ]
                    print("scene", idx, i, fruit, obj, dst, flush=True)
                elif name != "continue":
                    break
            b = env.data.body(CUBES[obj])
            delta = np.linalg.norm(b.xpos[:2] - SPOTS[dst - 4]) * 1000
            moved = (
                max(
                    np.linalg.norm(env.data.body(a).xpos[:2] - p[k])
                    for k, a in enumerate(CUBES)
                    if k != obj
                )
                * 1000
            )
            ok = (
                dst >= 4
                and name == "advance"
                and delta < 12
                and moved <= 3
                and top_face(b) == f[obj]
            )
            n += int(ok)
            print(
                "tick",
                tick,
                name,
                "delta",
                round(delta, 2),
                "others",
                round(moved, 2),
                "pass",
                ok,
                flush=True,
            )
            if idx == 5:
                break
        print("passed", n, "of 6", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
