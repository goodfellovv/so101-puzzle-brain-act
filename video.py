"""Render a logged autonomous rollout with its original camera settings."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from sim import CAMERAS, HEIGHT, WIDTH, Sim


def render(trial, output):
    plan = json.loads((trial.parent / "plan.json").read_text())
    with np.load(trial, allow_pickle=False) as data:
        poses = data["qpos"]
        command = str(data["command"])
    sim = Sim(light_render=plan["light_render"])
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH * 2}x{HEIGHT}",
        "-framerate",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        "-metadata",
        f"title={command}",
        str(output),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for pose in poses:
                sim.data.qpos[:] = pose
                mujoco.mj_forward(sim.model, sim.data)
                frames = sim.frames()
                encoder.stdin.write(np.concatenate([frames[c] for c in CAMERAS], axis=1).tobytes())
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg exited {encoder.returncode}")
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.trial, args.output)
