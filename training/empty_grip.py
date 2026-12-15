"""Fault injection only, never imported by a policy or by formal evaluation."""

import sys

import numpy as np

from brain_act.hierarchy import load
from brain_act.router import Observation
from task import COMMANDS, layout
from training.rollin import Sim, diagnostics, step


def test_empty(checkpoint, seed=86611):
    actor = load(checkpoint)
    s = Sim(light_render=True)
    successes = 0
    try:
        for i, fruit in enumerate(list(COMMANDS)[:3]):
            layout(s, seed, i, fruit)
            actor.reset()

            def predict(fruit=fruit):
                frames = s.frames()
                return actor(
                    Observation(
                        COMMANDS[fruit],
                        frames["top"],
                        frames["wrist"],
                        s.data.qpos[s._joint_qpos].copy(),
                    )
                )

            first = predict()
            cell = actor.cell
            first[:, 5] = np.maximum(first[:, 5], 0.49)
            step(s, first)
            empty = not diagnostics(s, cell)[3]
            second = predict()
            recovery = actor.decision
            if second is None:
                continue
            step(s, second)
            third = predict()
            retry = actor.decision
            if third is None:
                continue
            step(s, third)
            success = bool(
                empty
                and recovery[0] == "recover"
                and retry[0] == "pick"
                and diagnostics(s, cell)[3]
            )
            print(i, fruit, empty, recovery, retry, success)
            successes += success
    finally:
        s.close()
    print("recovered", successes, "/3")


if __name__ == "__main__":
    test_empty(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 86611)
