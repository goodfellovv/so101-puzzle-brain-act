"""Reproduce the first 52 predictions from RGB, comparing with a write-only trace."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import load_attempt
from brain_act.neural import text_input
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from task import COMMANDS
from training.auto_attempt import control
from training.auto_reference import OUT, angles, setup, step


@torch.inference_mode()
def run(path, opening="u12"):
    setup()
    model = load_attempt(OUT, "u16", opening)
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    predictions = []
    model.act.orient.motor.commands.register_forward_hook(
        lambda m, x, y: predictions.append(y)
    )
    try:
        layout(env, 318583, 0, "клубника")
        rig.apply(sample(318583, 0))
        state = model.initial(angles(env))
        text = text_input(COMMANDS["клубника"])
        results = []
        for t in range(52):
            frames = env.frames(["top", "wrist"])
            q = angles(env)
            action, end, nxt = control(model, text, frames, q, state)
            assert len(predictions) == 1 and predictions.pop() is action
            assert end.item() <= 0
            results.append(np.r_[q[0], action[0], nxt[0][0]])
            if t < 51:
                step(env, action)
                state = nxt
        # The comparison log is not loaded until all predictions have been made.
        ref = np.load(path, allow_pickle=False)
        np.testing.assert_array_equal(np.stack(results), ref[:52, :32])
        print("verified 52/52 measurements, actions, goals and motor layer outputs")
        mirror = dict(frames, wrist=frames["wrist"][:, ::-1].copy())
        other, _, _ = control(model, text, mirror, q, state)
        print("seed 318583 episode 0 tick", t)
        for key, image in frames.items():
            print(key, image.shape, hashlib.sha256(image.tobytes()).hexdigest())
        print("measured", q[0].numpy())
        print("raw motor output", action[0].numpy())
        sent = action[0].numpy().astype(float).clip(*env.model.actuator_ctrlrange.T)
        print("after joint limits", sent)
        print("mirrored wrist only", other[0].numpy())
        print("max absolute change in radians", float((action - other).abs().max()))
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "path", nargs="?", type=Path, default=Path("outputs/autonomous/u17.npy")
    )
    p.add_argument("--opening", choices=["u12", "u19"], default="u12")
    run(**vars(p.parse_args()))
