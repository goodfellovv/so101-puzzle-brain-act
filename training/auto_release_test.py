"""Isolated drop assay from verified development states, with an independent scorer."""

import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.autonomous import InHandVision, load_opening, load_release
from brain_act.neural import text_input
from expert.expert import set_state
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from task import COMMANDS, yaw_of
from training.auto_opening import frame
from training.auto_reference import DATA, OUT, angles, image, scene, setup, step
from training.auto_turn_test import decision
from training.float_teacher import measure
from training.rollin import diagnostics


def fixture(s, rig, opening, vision, m, i):
    seed = 318580
    scene(s, rig, seed, i)
    cmd = text_input(list(COMMANDS.values())[i % 6])
    *_, site = opening(cmd, frame(s))
    held = np.load(DATA / f"held{i}.npz")
    optics = torch.from_numpy(held["optics"])
    set_state(s, held["physics"])
    rig.apply(sample(seed, i))
    grip = decision(vision, m.adapt.correct(image(s), optics[:, :6]), i)[:, :3]
    # Replay creates only the initial condition, before the release test.
    trace = np.load(Path("outputs/autonomous/u10-turn") / f"{i:02}.npy")
    for row in trace[:-1]:
        np.testing.assert_array_equal(angles(s)[0].numpy(), row[:6])
        step(s, torch.tensor(row[6:12])[None])
    np.testing.assert_array_equal(angles(s)[0].numpy(), trace[-1, :6])
    assert trace[-1, -1] > 0
    for j, cube in enumerate(CUBES):
        if j != i % 4:
            s.data.joint(cube + "_free").qpos[:2] = [0.49, 0.08 * j]
    mujoco.mj_forward(s.model, s.data)
    _, _, r, held = diagnostics(s, i % 4)
    assert held
    face = int(np.argmax(FACE_NORMALS @ r[2]))
    yaw = (i % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
    return (torch.eye(4)[[i % 4]], site, grip, torch.eye(3)[[i % 3]], optics), (
        face,
        yaw,
    )


@torch.inference_mode()
def run(name="u13"):
    setup()
    m = load_release(OUT / f"{name}.pt")
    opening = load_opening(OUT / "u12.pt")
    vision = InHandVision().eval()
    vision.load_state_dict(torch.load(OUT / "u08.pt", weights_only=True))
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    start = time.monotonic()
    passed = 0
    folder = Path("outputs/autonomous") / f"{name}-release"
    folder.mkdir(exist_ok=True, parents=True)
    try:
        for i in range(8):
            inputs, expected = fixture(s, rig, opening, vision, m, i)
            hidden = m.initial(angles(s))
            rows = []
            for t in range(450):
                w, q = image(s), angles(s)
                a, stop, hidden = m(w, q, *inputs, hidden)
                rows.append(np.r_[q[0], a[0], hidden[0][0], hidden[1][0], stop])
                if stop.item() > 0:
                    break
                step(s, a)
            site = inputs[1][0].numpy()
            correct, errors = measure(s, i % 4, site, *expected)
            ok = correct and stop.item() > 0
            print(
                "trial",
                i,
                "success",
                ok,
                "site",
                site.round(4),
                "errors mm deg",
                np.round(errors, 3),
                "stop",
                stop.item() > 0,
                "focus",
                int(hidden[0].argmax()),
                "ticks",
                t + 1,
                "s",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            np.save(folder / f"{i:02}.npy", np.stack(rows))
            passed += int(ok)
            if i + 1 - passed >= 3:
                break
    finally:
        s.close()
    print("passed", passed, "/", i + 1, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
