"""Diagnostic replay only. Compare in-hand vision with the orientation after a U06 grasp."""

from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import InHandVision, load_grasp
from brain_act.floating import load
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from training.auto_reference import OUT, SOURCE, angles, held, image, scene, setup, step
from training.rollin import diagnostics
from training.train_brain import ALL, BASES, token


@torch.no_grad()
def compose():
    m = InHandVision().eval()
    enc = load(SOURCE).act.contact
    m.read.load_state_dict(enc.read.state_dict())
    m.intent.load_state_dict(enc.intent.state_dict())
    m.policy.load_state_dict(torch.load(OUT / "u07.pt", weights_only=True))
    torch.save(m.state_dict(), OUT / "u08.pt")
    return m


@torch.inference_mode()
def run():
    setup()
    m = compose()
    grasp = load_grasp(OUT / "u06.pt")
    s = PixelSim()
    rig = Rig(s)
    remove_tape(s)
    decisions = orientations = 0
    seed = 318580
    try:
        for i in range(8):
            origin = scene(s, rig, seed, i)
            data = np.load(Path("outputs/autonomous") / f"u06-{seed}" / f"{i:02}.npy")
            ref = grasp.adapt.encode(image(s))
            for row in data[:-1]:
                np.testing.assert_array_equal(angles(s)[0].numpy(), row[:6])
                step(s, torch.tensor(row[6:12])[None])
            np.testing.assert_array_equal(angles(s)[0].numpy(), data[-1, :6])
            assert data[-1, -1] > 0 and held(s, i, origin)[0]
            rgb = grasp.adapt.correct(image(s), ref)
            faces = torch.eye(6)
            cell = torch.eye(4)[[i % 4]].expand(6, -1)
            prev = torch.eye(4)[[3]].expand(6, -1)
            value, eye = m(rgb.expand(6, -1, -1, -1), faces, cell, prev)
            action = value.argmax(-1)
            # Ground truth is read only after the network prediction.
            _, _, r, ok = diagnostics(s, i % 4)
            assert ok
            k = token(r)
            labels = torch.eye(24)[[token(ALL[k] @ b) for b in BASES]]
            reference = m.policy(labels, cell, prev).argmax(-1)
            acc = int((action == reference).sum())
            print(
                i,
                "visual",
                int(eye[0].argmax()),
                "physical",
                k,
                "decisions",
                action.tolist(),
                "matches",
                acc,
                flush=True,
            )
            orientations += int(int(eye[0].argmax()) == k)
            decisions += acc
        print(
            "orientation",
            orientations,
            "/8 action agreement",
            decisions,
            "/48",
            flush=True,
        )
    finally:
        s.close()


if __name__ == "__main__":
    run()
