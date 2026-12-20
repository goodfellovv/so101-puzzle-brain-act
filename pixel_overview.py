"""Synchronize the ten recorded top views from a recorded evaluation."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pixel_render import PixelSim
from robust_scene import Rig


def render(folder, output, speed):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    if (
        not report["complete"]
        or plan["distribution"]
        not in ("pixel-v1", "neural-v1", "robust-v1", "robust-clean", "floating-v1")
        or speed < 1
    ):
        raise ValueError("Expected a complete camera run and a positive speed")
    poses = []
    first = []
    for i in range(10):
        with np.load(folder / f"{i:02}.npz") as record:
            poses.append(record["qpos"])
            if "conditions" in plan:
                first.append(record["top0"])
    end = max(map(len, poses)) - 1
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 30)
    text = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 19)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 17)
    env = PixelSim()
    rig = Rig(env)
    title_text = "SO-101    /    Сборка фруктов"
    if plan["distribution"] == "robust-v1":
        title_text = "SO-101    /    Разный свет и ракурс"
    if plan["distribution"] == "floating-v1":
        from floating_scene import remove_tape

        remove_tape(env)
        title_text = "SO-101    /    Сеть выбирает место сборки"
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1680x760",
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
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        frozen = {}
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for n in [*range(0, end, speed), end]:
                frame = Image.new("RGB", (1680, 760), "#101922")
                d = ImageDraw.Draw(frame)
                d.text(
                    (24, 16),
                    title_text,
                    font=title,
                    fill="#ecf8fa",
                )
                d.text(
                    (1656, 22),
                    f"MuJoCo    /    Такт {n:04d}    /    ×{speed}",
                    font=text,
                    fill="#b9ccdc",
                    anchor="ra",
                )
                for i, row in enumerate(report["trials"]):
                    left, top = 24 + (i % 5) * 328, 70 + (i // 5) * 308
                    if i not in frozen:
                        env.data.qpos[:] = poses[i][min(n, len(poses[i]) - 1)]
                        if "conditions" in plan:
                            rig.apply(plan["conditions"][i])
                        else:
                            mujoco.mj_forward(env.model, env.data)
                        top_rgb = env.frames(["top"])["top"]
                        if n == 0 and first:
                            np.testing.assert_array_equal(top_rgb, first[i])
                        rgb = Image.fromarray(top_rgb)
                        if n >= len(poses[i]) - 1:
                            frozen[i] = rgb
                    else:
                        rgb = frozen[i]
                    d.text(
                        (left, top),
                        f"{i:02}   {row['command']}",
                        font=small if "site" in row else text,
                        fill="#f3f8f8",
                    )
                    if "site" in row:
                        x, y = np.rint(np.array(row["site"]) * 1000).astype(int)
                        d.text(
                            (left + 319, top),
                            f"{x}, {y:+d} мм",
                            font=small,
                            fill="#65debf",
                            anchor="ra",
                        )
                    frame.paste(rgb, (left, top + 30))
                    status = "Выполнение"
                    color = "#293b49"
                    if i in frozen:
                        cells = sum(c["success"] for c in row["cells"])
                        status = f"{cells}/4    ·    " + (
                            "Собрано"
                            if row["success"]
                            else "STOP без сборки"
                            if row["stopped"]
                            else "Лимит тактов"
                        )
                        color = "#07675d" if row["success"] else "#933f33"
                    d.rectangle((left, top + 270, left + 319, top + 296), fill=color)
                    d.text((left + 8, top + 272), status, font=small, fill="white")
                d.text((24, 707), "Seed    " + plan["seed"], font=small, fill="#b9ccdc")
                wins = sum(report["trials"][k]["success"] for k in frozen)
                d.text(
                    (1656, 701),
                    f"Полные сборки    {wins} / 10",
                    anchor="ra",
                    font=title,
                    fill="#65debf",
                )
                packed = frame.tobytes()
                for _ in range(90 if n == end else 1):
                    encoder.stdin.write(packed)
        if encoder.returncode:
            raise RuntimeError("ffmpeg failed")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--speed", type=int, default=6)
    render(**vars(p.parse_args()))
