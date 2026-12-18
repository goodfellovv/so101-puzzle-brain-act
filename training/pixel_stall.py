"""Inject motion without target progress outside the control loop."""

import sys

import mujoco
import numpy as np
import torch

from brain_act.pixel import load, tensor
from pixel_layout import layout
from pixel_render import PixelSim
from task import COMMANDS


@torch.inference_mode()
def probe(path):
    m = load(path)
    s = PixelSim()
    wins = 0
    try:
        for i, fruit in enumerate(list(COMMANDS)[:3]):
            layout(s, 627216, i, fruit)
            m.reset()
            q = s.data.qpos[:6].copy()
            events = []
            for j in range(210):
                s.data.qpos[:6] = q + [
                    0.33 * np.sin(j / 4),
                    0.15 * np.sin(j),
                    0.13 * np.cos(j),
                    0,
                    0.1 * np.sin(j),
                    0.3,
                ]
                mujoco.mj_forward(s.model, s.data)
                obs = s.frames(["top"])
                name, goal = m.brain(COMMANDS[fruit], tensor(obs["top"]))
                if name != "continue":
                    events.append((5 * j, name, goal))
                    if len(events) >= 4:
                        break
            ok = [e[1] for e in events] == [
                "start",
                "retry",
                "retry",
                "skip",
            ] and events[0][2] == events[1][2] == events[2][2] != events[3][2]
            print(i, ok, events, flush=True)
            wins += int(ok)
    finally:
        s.close()
    print("passed", wins, "/3")


if __name__ == "__main__":
    probe(sys.argv[1])
