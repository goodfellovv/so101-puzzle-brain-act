"""Render two simulation cameras and the recorded network commands. No policy calls."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pixel_render import PixelSim
from robust_scene import Rig


def render(trial, output, label, speed):
    if speed < 1:
        raise ValueError("speed must be positive")
    with np.load(trial) as f:
        joints = f["qpos"]
        action = f["action"]
        command = str(f["command"])
        goals = f["goal"]
        site = f["site"][0] if "site" in f else None
    env = PixelSim()
    plan_path = trial.parent / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    if site is not None:
        from floating_scene import remove_tape

        remove_tape(env)
    if "conditions" in plan:
        Rig(env).apply(plan["conditions"][int(trial.stem)])
    elif site is not None:
        Rig(env).apply(json.loads(trial.with_suffix(".json").read_text())["conditions"])

    fonts = Path("/usr/share/fonts/truetype/dejavu")
    body = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 19)
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 29)
    mono = ImageFont.truetype(str(fonts / "DejaVuSansMono.ttf"), 18)
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1328x700",
        "-framerate",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "1",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for n in [*range(0, len(joints) - 1, speed), len(joints) - 1]:
                env.data.qpos[:] = joints[n]
                mujoco.mj_forward(env.model, env.data)
                obs = env.frames()
                if n == 0 and ("conditions" in plan or site is not None):
                    with np.load(trial) as f:
                        for name in ("top", "wrist"):
                            np.testing.assert_array_equal(obs[name], f[name + "0"])
                frame = Image.new("RGB", (1328, 700), "#101922")
                d = ImageDraw.Draw(frame)
                d.text((16, 12), command, font=title, fill="#fcfcfc")
                d.text(
                    (1312, 18),
                    f"SO-101   /   MuJoCo   /   {label}   /   ×{speed}",
                    font=body,
                    fill="#b5ccdc",
                    anchor="ra",
                )
                if site is not None:
                    x, y = site * 1000
                    d.text(
                        (1312, 62),
                        f"Центр от мозга  ({x:.1f}, {y:+.1f}) мм",
                        anchor="ra",
                        font=body,
                        fill="#fcfcfc",
                    )
                for i, (name, caption) in enumerate(
                    [("top", "Вид сверху"), ("wrist", "Камера кисти")]
                ):
                    left = 16 + i * 656
                    d.text((left, 62), caption, font=body, fill="#62e2c6")
                    frame.paste(
                        Image.fromarray(obs[name]).resize(
                            (640, 480), Image.Resampling.BILINEAR
                        ),
                        (left, 92),
                    )
                d.text(
                    (16, 592),
                    f"Такт {n:04d}   /   {n / 30:.1f} с",
                    font=body,
                    fill="#fcfcfc",
                )
                if n < len(action):
                    cube, side, quarter, cell = goals[n]
                    d.text(
                        (1312, 592),
                        f"Кубик {cube}     Грань {side}     Поворот {quarter * 90}°     Клетка {cell}",
                        anchor="ra",
                        font=body,
                        fill="#fcfcfc",
                    )
                    u = "   ".join(f"{v:+.5f}" for v in action[n])
                    d.text(
                        (16, 642),
                        f"ACT  →  суставы, рад       {u}",
                        font=mono,
                        fill="#62e2c6",
                    )
                else:
                    d.text(
                        (16, 642),
                        "Конечное положение после 30 тактов без новых команд",
                        font=body,
                        fill="#b5ccdc",
                    )
                packed = frame.tobytes()
                for _ in range(60 if n == len(joints) - 1 else 1):
                    encoder.stdin.write(packed)
        if encoder.returncode:
            raise RuntimeError("video encoder failed")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--speed", type=int, default=5)
    render(**vars(p.parse_args()))
