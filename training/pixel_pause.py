"""Development only. Give a target a small displacement, then leave it stationary."""

import sys

import mujoco
import numpy as np
import torch

from brain_act.pixel import load, tensor
from pixel_layout import layout
from pixel_render import PixelSim
from sim import CUBES
from task import COMMANDS


@torch.inference_mode()
def probe(path):
    policy = load(path)
    env = PixelSim()
    try:
        fruit = next(iter(COMMANDS))
        layout(env, 627216, 0, fruit)
        cmd = COMMANDS[fruit]
        arm = env.data.qpos[:6].copy()
        initial, target = policy.brain(cmd, tensor(env.frames(["top"])["top"]))
        assert initial == "start"
        cube = env.data.joint(CUBES[target.cube] + "_free")
        start = cube.qpos[:2].copy()
        print("target", target, "initial", start)
        for t in range(5, 1851, 5):
            arm_delta = [0.24 * np.cos(t / 9), 0.1 * np.sin(t / 15), 0, 0, 0, 0.2]
            env.data.qpos[:6] = arm + arm_delta
            cube.qpos[1] = start[1] - np.sign(start[1]) * 0.025 * np.clip(
                (t - 150) / 30, 0, 1
            )
            mujoco.mj_forward(env.model, env.data)
            event, goal = policy.brain(cmd, tensor(env.frames(["top"])["top"]))
            if t % 100 == 0:
                print(
                    t, round(policy.brain.progress, 3), round(policy.brain.success, 3)
                )
            if event != "continue":
                print(
                    t,
                    event,
                    goal,
                    "delay",
                    t - 180,
                    "passed",
                    event == "retry" and goal == target and 0 <= t - 180 <= 300,
                )
                return
        print("no retry")
    finally:
        env.close()


if __name__ == "__main__":
    probe(sys.argv[1])
