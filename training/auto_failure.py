"""Offline-only inspection of commands, images and physical errors at contact."""

from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import InHandVision, load_opening, load_orient, load_release
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from training.auto_reference import OUT, angles, image, scene, setup, step
from training.auto_release_test import fixture
from training.float_teacher import measure


@torch.inference_mode()
def inspect():
    setup()
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    root = Path("outputs/autonomous")
    m = load_orient(OUT / "u11.pt")
    try:
        scene(s, rig, 318581, 0)
        ref = m.adapt.encode(image(s))
        for t, row in enumerate(np.load(root / "u11-318581/00.npy")):
            np.testing.assert_array_equal(angles(s)[0].numpy(), row[:6])
            if t in (1145, 1151, 1155, 1160, 1200, 1550, 2250):
                rgb = m.adapt.correct(image(s), ref)
                v = m.wrist(rgb[:, :, ::2, ::2]).softmax(1)
                print(
                    "U11",
                    t,
                    "wrist",
                    v.numpy().round(4),
                    "attention",
                    m.motor.appearance(v).softmax(1).numpy().round(5),
                    "jaw target/action",
                    row[23].round(5),
                    row[11].round(5),
                    flush=True,
                )
            step(s, torch.tensor(row[6:12])[None])
        opening = load_opening(OUT / "u12.pt")
        vision = InHandVision().eval()
        vision.load_state_dict(torch.load(OUT / "u08.pt", weights_only=True))
        m = load_release(OUT / "u13.pt")
        for i in range(3):
            data, expected = fixture(s, rig, opening, vision, m, i)
            prev = -1
            for t, row in enumerate(np.load(root / f"u13-release/{i:02}.npy")):
                np.testing.assert_array_equal(angles(s)[0].numpy(), row[:6])
                focus = row[12:-7].argmax()
                if prev != focus and 8 <= focus <= 14:
                    ok, d = measure(s, i % 4, data[1][0].numpy(), *expected)
                    print(
                        "U13",
                        i,
                        t,
                        "focus",
                        focus,
                        "score",
                        ok,
                        "errors",
                        np.round(d, 3),
                        flush=True,
                    )
                prev = focus
                step(s, torch.tensor(row[6:12])[None])
    finally:
        s.close()


if __name__ == "__main__":
    inspect()
