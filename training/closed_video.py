"""Offline video of the scored trajectories. Check the rendered views against the log."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
PAPER = "#F3F4EC"
TEXT = "#112E36"
TEAL = "#086859"
RED = "#A53B25"


def font(size, bold=False):
    return ImageFont.truetype(FONT + ("-Bold" if bold else "") + ".ttf", size)


def encode(path, width, height):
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
            f"{width}x{height}",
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


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def read(path):
    with np.load(path) as log:
        return log["qpos"], log["sha256"]


def mosaic(folder, output, stride=6):
    plan = json.loads((folder / "plan.json").read_text())
    rows = json.loads((folder / "results.json").read_text())["trials"]
    assert len(rows) == 10
    q, hashes = zip(*(read(folder / f"{i:02}.npz") for i in range(10)), strict=True)
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    end = max(map(len, q)) - 1
    cards = [None] * 10
    width, height = 1728, 828
    process = encode(output, width, height)
    label, small, headline, sub = font(19, True), font(16), font(34, True), font(21)
    checked = 0
    base = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(base)
    pen.rectangle((0, 0, width, 114), fill=TEXT)
    pen.text((36, 16), "SO-101    /    Сборка фруктов", font=headline, fill="white")
    pen.text(
        (37, 71),
        "MuJoCo      •      10 одновременных повторов      •      Вид сверху      •      Без разметки стола",
        font=sub,
        fill="#A7DCD4",
    )
    pen.text(
        (36, 764),
        f"{stride * 20 / 30:g}×     •     30 команд в секунду симуляции     •     Завершённые сцены остаются на экране",
        font=small,
        fill=TEXT,
    )
    pen.text((36, 792), f"Seed   {plan['seed']}", font=small, fill=TEXT)
    try:
        for tick in [*range(0, end, stride), end]:
            canvas = base.copy()
            pen = ImageDraw.Draw(canvas)
            passed, done = 0, 0
            for i, (row, positions) in enumerate(zip(rows, q, strict=True)):
                j = min(tick, len(positions) - 1)
                finished = j == len(positions) - 1
                if (
                    cards[i] is None
                    or not finished
                    or tick - stride < len(positions) - 1
                ):
                    env.data.qpos[:] = positions[j]
                    rig.apply(plan["conditions"][i])
                    view = env.frames(["top"])["top"]
                    if j < len(hashes[i]):
                        assert digest(view) == hashes[i][j, 0], (i, j)
                        checked += 1
                    cards[i] = Image.fromarray(view)
                x = 32 + 336 * (i % 5)
                y = 136 + 312 * (i // 5)
                status = f"{min(j, row['steps'])}"
                color = TEXT
                if finished:
                    done += 1
                    passed += row["success"]
                    status = f"{sum(c['success'] for c in row['cells'])}/4"
                    color = TEAL if row["success"] else RED
                    if not row["stopped"]:
                        status = "Лимит   " + status
                pen.rounded_rectangle((x, y, x + 319, y + 283), radius=8, fill=color)
                pen.text(
                    (x + 10, y + 8),
                    f"{i:02}   {plan['fruits'][i].capitalize()}",
                    font=label,
                    fill="white",
                )
                pen.text(
                    (x + 309, y + 9), status, font=small, fill="white", anchor="ra"
                )
                canvas.paste(cards[i], (x, y + 39))
                pen.rectangle(
                    (x, y + 279, x + int(j * 319 / (len(positions) - 1)), y + 283),
                    fill="#39B6A1" if not finished else color,
                )
            pen.text(
                (width - 36, 18),
                f"Собрано   {passed} / 10",
                fill="white",
                font=headline,
                anchor="ra",
            )
            pen.text(
                (width - 36, 70),
                f"Завершено {done} из 10    •    {tick / 30:.1f} с",
                fill="#A7DCD4",
                font=sub,
                anchor="ra",
            )
            if tick == end:
                canvas.save(output.with_suffix(".png"))
            repeats = 60 if tick == end else 26 if not tick else 1
            buf = canvas.tobytes()
            for _ in range(repeats):
                process.stdin.write(buf)
            if tick % 600 == 0:
                print("frame", tick, "/", end, "verified", checked, flush=True)
    finally:
        env.close()
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoder failed")
    print(output, "verified top RGB frames", checked, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stride", type=int, default=6)
    mosaic(**vars(p.parse_args()))
