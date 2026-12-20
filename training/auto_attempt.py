"""One continuous first attempt. Only the scorer reads the object state after the run."""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import load_attempt
from brain_act.neural import text_input
from floating_scene import remove_tape, score_at
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from task import COMMANDS
from training.auto_reference import OUT, angles, setup, step


def rgb(w):
    return torch.from_numpy(w).permute(2, 0, 1)[None].float() / 255


def control(model, instruction, frames, q, memory):
    return model(instruction, rgb(frames["top"]), rgb(frames["wrist"]), q, memory)


def movie(path):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "640x240",
            "-r",
            "20",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


@torch.inference_mode()
def run(release, record=False, opening="u12"):
    setup()
    model = load_attempt(OUT, release, opening)
    name = "u19" if opening == "u19" else "u17"
    folder = Path("outputs/autonomous")
    folder.mkdir(exist_ok=True, parents=True)
    env = PixelSim()
    remove_tape(env)
    seed = 318583
    rig = Rig(env)
    fruit = "клубника"
    instruction = text_input(COMMANDS[fruit])
    start = time.monotonic()
    process = movie(folder / f"SO101-{name.upper()}-attempt.mp4") if record else None
    rows = []
    try:
        layout(env, seed, 0, fruit)
        rig.apply(sample(seed, 0))
        state = model.initial(angles(env))
        print("release", release, "seed", seed, "command", COMMANDS[fruit], flush=True)
        for t in range(2900):
            frames = env.frames(["top", "wrist"])
            q = angles(env)
            action, end, state = control(model, instruction, frames, q, state)
            goal = state[0][0]
            orient, drop, choice = state[2]
            if process and t % 3 == 0:
                process.stdin.write(
                    np.hstack((frames["top"], frames["wrist"])).tobytes()
                )
            rows.append(np.r_[q[0], action[0], goal, orient[-1][0], choice[0], end])
            if not t:
                print("goal", goal.tolist(), flush=True)
            if t % 150 == 0 or end.item() > 0:
                print(
                    "tick",
                    t,
                    "option",
                    orient[-1][0].int().tolist(),
                    "release",
                    choice[0].int().tolist(),
                    "attention",
                    int(orient[0].argmax()),
                    int(orient[1].argmax()),
                    int(drop[0].argmax()),
                    "joint output",
                    action[0].numpy().round(5),
                    flush=True,
                )
            if end.item() > 0:
                break
            step(env, action)
        log = np.stack(rows)
        np.save(folder / f"{name}.npy", log)
        assert np.all(log[:, 12:32] == log[0, 12:32])
        result = score_at(env, fruit, goal[-2:].numpy())
        cell = int(goal[14:18].argmax())
        info = result["cells"][cell]
        print(
            "cell",
            cell,
            info,
            "withdrawn",
            result["withdrawn"],
            "stop",
            bool(end.item() > 0),
            flush=True,
        )
        passed = info["success"] and result["withdrawn"] and end.item() > 0
        print(
            "first piece",
            int(passed),
            "/ 1",
            "ticks",
            t + 1,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if process:
            for _ in range(30):
                process.stdin.write(
                    np.hstack((frames["top"], frames["wrist"])).tobytes()
                )
    finally:
        env.close()
        if process:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("video encoder failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("release", choices=("u14", "u16"))
    p.add_argument("--opening", choices=("u12", "u19"), default="u12")
    p.add_argument("--record", action="store_true")
    run(**vars(p.parse_args()))
