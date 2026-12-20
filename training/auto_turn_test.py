"""Measure physical outcomes of one decision. Only the scorer sees the cube bodies."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

from brain_act.autonomous import InHandVision, TurnACT
from expert.expert import set_state
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig, sample
from training.auto_reference import DATA, OUT, angles, image, scene, setup, step
from training.rollin import diagnostics
from training.train_brain import TRANSFORMS


def decision(brain, rgb, i):
    v, _ = brain(rgb, torch.eye(6)[[i % 6]], torch.eye(4)[[i % 4]], torch.eye(4)[[3]])
    return torch.eye(6)[v.argmax(1)]


def load_turn(name):
    sd = torch.load(OUT / f"{name}.pt", weights_only=True)
    act = TurnACT(sd["track.embed.weight"].shape[1])
    act.load_state_dict(sd)
    brain = InHandVision()
    brain.load_state_dict(torch.load(OUT / "u08.pt", weights_only=True))
    return act.eval(), brain.eval()


@torch.inference_mode()
def run(name):
    setup()
    model, brain = load_turn(name)
    folder = Path("outputs/autonomous") / (name + "-turn")
    folder.mkdir(exist_ok=True, parents=True)
    s = PixelSim()
    rig = Rig(s)
    remove_tape(s)
    count = 0
    start = time.monotonic()
    try:
        for i in range(8):
            seed = 318580
            scene(s, rig, seed, i)
            record = np.load(DATA / f"held{i}.npz")
            set_state(s, record["physics"])
            rig.apply(sample(seed, i))
            grip = pad(torch.from_numpy(record["mode"]), (0, 3))
            optics = torch.from_numpy(record["optics"])
            q = angles(s)
            state = model.initial(q)
            rgb = model.adapt.correct(image(s), optics[:, :6])
            choice = decision(brain, rgb, i)
            turn = choice[:, :3]
            _, _, before, valid = diagnostics(s, i % 4)
            assert valid and turn.sum().item() == 1
            prev = -1
            trace = []
            for t in range(500):
                w, q = image(s), angles(s)
                a, stop, state = model(w, q, grip, turn, optics, state)
                key = int(state[0].argmax(1))
                trace.append(np.r_[q[0], a[0], state[0][0], state[1][0], stop])
                if key != prev or t % 70 == 0:
                    print(
                        i,
                        t,
                        "focus",
                        key,
                        round(float(state[0].max()), 3),
                        "measured",
                        q[0].numpy().round(3),
                        "aim",
                        state[1][0].numpy().round(3),
                        flush=True,
                    )
                prev = key
                if stop.item() > 0:
                    break
                step(s, a)
            _, _, after, held = diagnostics(s, i % 4)
            correct = held and np.array_equal(
                after, TRANSFORMS[int(turn.argmax())] @ before
            )
            ok = correct and stop.item() > 0
            count += int(ok)
            print(
                "trial",
                i,
                "success",
                ok,
                "turn",
                int(turn.argmax()),
                "hold",
                held,
                "orientation",
                correct,
                "ticks",
                t + 1,
                "s",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            np.save(folder / f"{i:02}.npy", np.stack(trace))
            if i + 1 - count >= 3:
                break
    finally:
        s.close()
    print("passed", count, "/", i + 1, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
