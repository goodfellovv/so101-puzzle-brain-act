"""Render a verified eight-scene grasp test at real simulation speed from recorded positions."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig, sample


def render(output):
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    poses = [np.load(f"data/autonomous/held{i}.npz")["poses"] for i in range(8)]
    spec = [sample(318580, i) for i in range(8)]

    def font(n, bold=False):
        filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + filename, n)

    large = font(29, True)
    normal = font(18)
    small = font(16)
    width, H = 1328, 1168
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{H}",
        "-framerate",
        "15",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "19",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE)
    tiles = {}
    try:
        for tick in range(0, max(map(len, poses)) + 60, 2):
            frame = Image.new("RGB", (width, H), "#101a23")
            d = ImageDraw.Draw(frame)
            d.text(
                (16, 12),
                "SO-101    /    Захват одного заданного кубика",
                font=large,
                fill="#e8f4ff",
            )
            d.text(
                (width - 18, 20),
                "U06    /    MuJoCo    /    1×",
                font=normal,
                fill="#9db9cf",
                anchor="ra",
            )
            for i, series in enumerate(poses):
                j = min(tick, len(series) - 1)
                left = 12 + (i % 4) * 328
                top = 60 + (i // 4) * 534
                if i not in tiles or j != tiles[i][0]:
                    env.data.qpos[:] = series[j]
                    rig.apply(spec[i])
                    mujoco.mj_forward(env.model, env.data)
                    ims = env.frames(["top", "wrist"])
                    tiles[i] = (j, [Image.fromarray(ims[c]) for c in ("top", "wrist")])
                _, images = tiles[i]
                d.text(
                    (left + 4, top + 2),
                    f"Сцена {i + 1}   ·   кубик {i % 4}",
                    font=normal,
                    fill="#effaff",
                )
                ready = j == len(series) - 1
                info = "Удержание" if ready else f"Такт {j}"
                d.text(
                    (left + 316, top + 3),
                    info,
                    font=small,
                    fill="#57dfbf" if ready else "#a7bfd2",
                    anchor="ra",
                )
                for k, im in enumerate(images):
                    frame.paste(im, (left, top + 28 + 242 * k))
                d.rectangle(
                    (left, top + 510, left + 319, top + 514),
                    fill="#57dfbf" if ready else "#2c4655",
                )
            d.text(
                (16, H - 35),
                "Верхняя камера и камера кисти    ·    8 отдельных испытаний захвата    ·    Seed 318580",
                font=normal,
                fill="#a8bfd3",
            )
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        env.close()
    if proc.wait():
        raise RuntimeError("video encoder failed")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
