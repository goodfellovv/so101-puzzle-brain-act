"""Fresh continuous manipulation trials. Score only after a network stop or timeout."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import OrientACT, load_grasp, load_orient
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from training.auto_reference import OUT, angles, image, scene, setup, step
from training.auto_turn_test import load_turn
from training.rollin import diagnostics
from training.train_brain import BASES, Z


def package(source):
    grasp = load_grasp(OUT / "u06.pt")
    turn, value = load_turn(source)
    model = OrientACT(grasp, turn, value)
    torch.save(model.state_dict(), OUT / "u11.pt")


def request(i):
    return torch.cat(
        (torch.eye(4)[[i % 4]], torch.eye(6)[[i % 6]], torch.eye(4)[[i % 4]]), 1
    )


def score(env, i, release):
    _, _, measured, held = diagnostics(env, i % 4)
    predicted = (
        np.linalg.matrix_power(Z, int(release.argmax()) - 1) @ measured @ BASES[i % 6]
    )
    aligned = np.array_equal(predicted, np.eye(3))
    return held, aligned, bool(held and aligned and release.sum() > 0)


@torch.inference_mode()
def run(source=None, seed=318581, count=4, name="u11"):
    setup()
    if source:
        assert name == "u11"
        package(source)
    model = load_orient(OUT / f"{name}.pt")
    folder = Path("outputs/autonomous") / f"{name}-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    passed = 0
    start = time.monotonic()
    try:
        for i in range(count):
            scene(env, rig, seed, i)
            goal = request(i)
            hidden = model.initial(angles(env))
            rows = []
            for t in range(2400):
                wrist, q = image(env), angles(env)
                u, release, state = model(wrist, q, goal, hidden)
                rows.append(
                    np.r_[
                        q[0], u[0], state[-1][0], state[2][0], state[0][0], state[1][0]
                    ]
                )
                # An option can repeat. The initial-joints memory changes on a write.
                if t % 300 == 0 or not torch.equal(hidden[4], state[4]):
                    print(
                        "memory",
                        i,
                        t,
                        "choice",
                        state[-1][0].int().tolist(),
                        "attn",
                        int(state[0].argmax()),
                        int(state[1].argmax()),
                        "joints",
                        q[0].numpy().round(4),
                        flush=True,
                    )
                hidden = state
                if release.sum().item() > 0:
                    break
                step(env, u)
            held, aligned, ok = score(env, i, release)
            print(
                "trial",
                i,
                "success",
                ok,
                "held",
                held,
                "orientation",
                aligned,
                "stop",
                bool(release.sum()),
                "steps",
                t + 1,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            np.save(folder / f"{i:02}.npy", np.stack(rows))
            passed += int(ok)
            if i + 1 - passed >= 2:
                break
    finally:
        env.close()
    print("passed", passed, "/", i + 1, "seed", seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["u09", "u10"])
    p.add_argument("--seed", type=int, default=318581)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--name", choices=["u11", "u15"], default="u11")
    run(**vars(p.parse_args()))
