"""Development only. Test a new grasp actor with a fixed item request."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import load_grasp
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from training.auto_reference import (
    OUT,
    VALID_SEED,
    angles,
    held,
    image,
    scene,
    setup,
    step,
)


@torch.inference_mode()
def run(name, seed=VALID_SEED, count=8, start=0, delay=False, limit=400):
    setup()
    model = load_grasp(OUT / f"{name}.pt")
    env = PixelSim()
    rig = Rig(env)
    remove_tape(env)
    folder = Path("outputs/autonomous") / (
        name + "-" + str(seed) + ("-delay" if delay else "")
    )
    folder.mkdir(exist_ok=True, parents=True)
    successes = 0
    begin = time.monotonic()
    try:
        for i in range(start, start + count):
            origin = scene(env, rig, seed, i)
            goal = torch.eye(4)[i % 4 : i % 4 + 1]
            state = model.initial(angles(env))
            rows = []
            prev = -1
            ok = False
            for t in range(limit):
                w, q = image(env), angles(env)
                u, end, state = model(w, q, goal, state)
                key = int(state[0].argmax())
                rows.append(np.r_[q[0], u[0], state[0][0], state[1][0], end])
                if key != prev or t % 70 == 0 or end.item() > 0:
                    print(
                        "step",
                        i,
                        t,
                        key,
                        round(float(state[0].max()), 4),
                        "q",
                        q[0].numpy().round(4),
                        "pose",
                        state[1][0].numpy().round(4),
                        flush=True,
                    )
                prev = key
                # External disturbance only. The policy cannot observe the tick number.
                if end.item() > 0:
                    ok = held(env, i, origin)[0]
                    break
                if delay and 10 <= t < 25:
                    env.advance(telemetry=False)
                else:
                    step(env, u)
            for _ in range(15):
                env.advance(telemetry=False)
            last, h = held(env, i, origin)
            ok = ok and last
            successes += int(ok)
            np.save(folder / f"{i:02}.npy", np.array(rows))
            print(
                "trial",
                i,
                "success",
                ok,
                "height",
                h,
                "ticks",
                t + 1,
                "s",
                round(time.monotonic() - begin, 1),
                flush=True,
            )
            if (i - start + 1) - successes >= 3:
                break
    finally:
        env.close()
    print("held", successes, "/", i - start + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=VALID_SEED)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--delay", action="store_true")
    run(**vars(p.parse_args()))
