"""Control for the paired perturbation. Compare both networks on identical RGB inputs."""

import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from neural_trial import observe
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_disengagement import COMMAND, PRINT, net_state, setup


@torch.inference_mode()
def run():
    prepare()
    state = net_state()
    original = build(
        {k: v for k, v in state.items() if k not in ("resistance", "revision")}
    )
    candidate = build(state)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        cmd = text_input(COMMAND)
        bounds = env.model.actuator_ctrlrange[env._actuators].T
        total = hits = 0
        for i in range(4):
            setup(env, rig, i)
            a, b = original.initial(), candidate.initial()
            heights = []
            for j in range(205):
                args = (cmd, *observe(env))
                e, g, u, a = original(*args, a)
                decision, goal, y, b = candidate(*args, b)
                assert (
                    torch.equal(e, decision)
                    and torch.equal(g, goal)
                    and torch.equal(y, u)
                ), (i, j)
                total += 1
                if EVENTS[int(decision)] == "stop":
                    break
                if j == 0:
                    cube = CUBES[int(goal[0, :4].argmax())]
                env.step(
                    np.clip(y[0].numpy().astype(float), *bounds),
                    render=False,
                    telemetry=False,
                )
                heights.append(float(env.data.body(cube).xpos[2]))
            lift = max(heights, default=0.0)
            hits += int(lift > 0.055)
            print(i, j + 1, "peak mm", round(lift * 1000, 3), flush=True)
        print(
            "matched",
            total,
            "raised",
            hits,
            "passed",
            hits >= 3 and total == 820,
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    run()
