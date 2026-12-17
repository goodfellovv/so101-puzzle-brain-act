"""Render a logged autonomous rollout with its original camera settings."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from sim import CAMERAS, HEIGHT, WIDTH, Sim


def render(trial, output, *, stride=1, light=False):
    if stride < 1:
        raise ValueError("Stride must be positive")
    plan = json.loads((trial.parent / "plan.json").read_text())
    with np.load(trial, allow_pickle=False) as data:
        poses = data["qpos"]
        command = str(data["command"])
    sim = Sim(light_render=light or plan["light_render"])
    if plan.get("distribution") == "tabletop-v1":
        from transfer_layout import configure

        configure(sim, int(plan["seed"]), int(trial.stem))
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
        "-threads",
        "1",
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
            for index in range(0, len(poses), stride):
                pose = poses[index]
                sim.data.qpos[:] = pose
                mujoco.mj_forward(sim.model, sim.data)
                frames = sim.frames()
                encoder.stdin.write(np.concatenate([frames[c] for c in CAMERAS], axis=1).tobytes())
            if stride > 1:
                # Show the actual final configuration, even when stride skips it.
                sim.data.qpos[:] = poses[-1]
                mujoco.mj_forward(sim.model, sim.data)
                frames = sim.frames()
                final = np.concatenate([frames[c] for c in CAMERAS], axis=1).tobytes()
                for _ in range(45):
                    encoder.stdin.write(final)
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg exited {encoder.returncode}")
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=1, help="Record every Nth pose at 30 fps")
    parser.add_argument("--light", action="store_true", help="Use lighter robot visuals for video only")
    args = parser.parse_args()
    render(args.trial, args.output, stride=args.stride, light=args.light)
