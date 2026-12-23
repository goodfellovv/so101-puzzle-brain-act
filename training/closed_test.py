"""Development assays. The scorer sees state only outside the policy."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from brain_act.closed import load_motor
from floating_scene import remove_tape, score_at
from pixel_render import PixelSim
from task import COMMANDS
from training.auto_reference import angles, held, image, scene, step, target
from training.closed_data import OUT, RandomMount, prepare


@torch.inference_mode()
def run(name, stage, seed, count, start):
    prepare()
    net = load_motor(OUT / f"{name}.pt")
    s = PixelSim()
    rig = RandomMount(s)
    remove_tape(s)
    directory = Path("outputs/closed") / f"{name}-{stage}-{seed}"
    directory.mkdir(exist_ok=True, parents=True)
    total = 0
    begin = time.monotonic()
    try:
        for i in range(start, start + count):
            origin = scene(s, rig, seed, i)
            rig.vary(seed, i, shifted=i % 2 == 0)
            goal = target(i)
            hidden = net.initial()
            prev = -1
            rows = []
            delay = i % 4 >= 2 and stage == "pick"
            for tick in range({"pick": 350, "turn": 750, "cube": 1720}[stage]):
                q = angles(s)
                a, hidden = net(image(s), q, goal, hidden)
                action = int(hidden[0].argmax())
                key = int(hidden[1].argmax())
                rows.append(np.r_[q[0], a[0], action, key, hidden[2][0], hidden[-1][0]])
                if action != prev or tick % 160 == 0:
                    print(
                        "trial",
                        i,
                        tick,
                        "option",
                        action,
                        "focus",
                        key,
                        "q",
                        q[0].numpy().round(4),
                        "act",
                        a[0].numpy().round(4),
                        flush=True,
                    )
                if (
                    (stage == "pick" and action >= 2)
                    or (stage == "turn" and prev in (2, 3, 4) and action != prev)
                    or action == 9
                ):
                    break
                prev = action
                if delay and 10 <= tick < 25:
                    s.advance(telemetry=False)
                else:
                    step(s, a)
            np.save(directory / f"{i:02}.npy", np.stack(rows))
            if stage == "cube":
                result = score_at(s, list(COMMANDS)[i % 6], goal[0, -2:].numpy())
                info = result["cells"][i % 4]
                passed = info["success"] and result["withdrawn"]
                print("cell", i % 4, info)
            else:
                passed, z = held(s, i, origin)
                for _ in range(15):
                    s.advance(telemetry=False)
                stable, h = held(s, i, origin)
                passed = passed and stable and action >= 2 and action < 8
                print("lift mm", z, h, "delayed", delay)
            total += int(passed)
            print(
                "end",
                i,
                "ticks",
                tick,
                "success",
                passed,
                "total",
                total,
                "of",
                i - start + 1,
                "s",
                round(time.monotonic() - begin, 2),
                flush=True,
            )
            if stage == "pick" and i - start + 1 - total >= 2:
                break
    finally:
        s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("stage", choices=["pick", "turn", "cube"])
    p.add_argument("--seed", type=int, default=403271)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=8)
    run(**vars(p.parse_args()))
