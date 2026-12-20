"""A paired wrist intervention at exactly the same state and joint measurements."""

from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import load_grasp
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from training.auto_reference import OUT, angles, image, scene, setup, step


@torch.inference_mode()
def run():
    setup()
    model = load_grasp(OUT / "u06.pt")
    env = PixelSim()
    try:
        remove_tape(env)
        scene(env, Rig(env), 318580, 0)
        trace = np.load(Path("outputs/autonomous/u06-318580/00.npy"))
        goal = torch.eye(4)[[0]]
        state = model.initial(angles(env))
        for t in range(52):
            w, q = image(env), angles(env)
            act, _, nxt = model(w, q, goal, state)
            np.testing.assert_array_equal(q[0].numpy(), trace[t, :6])
            np.testing.assert_array_equal(act[0].numpy(), trace[t, 6:12])
            if t < 51:
                step(env, act)
                state = nxt
        other, _, _ = model(w.flip(3), q, goal, state)
        diff = float((act - other).abs().max())
        print("seed 318580 episode 0 tick", t, "RGB", list(w.shape))
        print("measured", q[0].numpy())
        print("action", act[0].numpy())
        print("mirrored", other[0].numpy())
        print("max difference", diff, "radians")
        assert diff >= 0.01
    finally:
        env.close()


if __name__ == "__main__":
    run()
