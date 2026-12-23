"""Inject missed grasps for training diagnostics only. No injected angle command."""

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from brain_act.neural import EVENTS, text_input
from floating_scene import remove_tape
from neural_trial import control_tick
from pixel_render import PixelSim
from sim import CUBES
from task import COMMANDS
from training.auto_reference import scene
from training.closed_data import OUT, RandomMount, prepare


@torch.inference_mode()
def run():
    prepare()
    net = load(OUT / "compare.pt")
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    passed = 0
    seed = 914217
    try:
        for i in range(4):
            scene(s, rig, seed, i)
            rig.vary(seed, i, shifted=i % 2 == 0)
            cmd = text_input(list(COMMANDS.values())[i])
            state = net.initial()
            prev = -1
            aborted = False
            bounds = s.model.actuator_ctrlrange[s._actuators].T
            for t in range(320):
                state, (_, _, q, event, goal, _, _) = control_tick(
                    s, net, cmd, state, bounds
                )
                action = int(state[1][0].argmax())
                name = EVENTS[event.item()]
                if t == 0:
                    first = goal
                if t == 76:
                    # Move the requested piece out of the fingers after perception.
                    body = CUBES[int(first[0, :4].argmax())]
                    s.data.joint(body + "_free").qpos[:2] = [0.46, 0.17]
                    mujoco.mj_forward(s.model, s.data)
                if action != prev or name != "continue":
                    print(
                        "trial",
                        i,
                        t,
                        name,
                        "option",
                        action,
                        "jaw",
                        round(float(q[0, -1]), 4),
                        flush=True,
                    )
                prev = action
                aborted |= action == 8
                if t and name != "continue":
                    break
            ok = (
                aborted
                and name == "retry"
                and torch.equal(goal, first)
                and np.isfinite(s.data.qpos).all()
            )
            passed += int(ok)
            print("recovery", bool(ok), passed, "of", i + 1, flush=True)
            if i + 1 - passed >= 2:
                break
    finally:
        s.close()


if __name__ == "__main__":
    run()
