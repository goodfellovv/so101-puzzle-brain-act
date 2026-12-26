"""Render both development runs from logs. Compare top and wrist RGB to the audit."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from floating_scene import remove_tape
from pixel_render import PixelSim
from training.closed_mount import RandomMount
from training.closed_video import PAPER, TEAL, TEXT, digest, encode, font, read


def video(output):
    sources = [
        Path("outputs/closed/visual-fixed-916205/00"),
        Path("outputs/closed/visual-mount-916205/01"),
    ]
    rows = [json.loads(p.with_suffix(".json").read_text()) for p in sources]
    traces = [read(p.with_suffix(".npz")) for p in sources]
    end = max(len(q) for q, _ in traces) - 1
    stride = 9
    env = PixelSim()
    remove_tape(env)
    rig = RandomMount(env)
    large, medium, small = font(27, True), font(21, True), font(17)
    canvas = Image.new("RGB", (1040, 946), PAPER)
    p = ImageDraw.Draw(canvas)
    p.rectangle((0, 0, canvas.width, 85), fill=TEXT)
    p.text(
        (28, 12),
        "SO-101    /    Выбор цели по истории наблюдений",
        font=large,
        fill="white",
    )
    p.text(
        (28, 52),
        "MuJoCo     •     Две отладочные сборки     •     V03     •     Seed 916205     •     Ускорение 6×",
        font=small,
        fill="#94DACC",
    )
    p.text(
        (28, 904),
        "Сверху — обзор стола. Снизу — камера на кисти. Обе записи проверены по хешам кадров.",
        font=small,
        fill=TEXT,
    )
    process = encode(output, *canvas.size)
    checked = 0
    try:
        for tick in [*range(0, end, stride), end]:
            for i, (row, (q, hashes)) in enumerate(zip(rows, traces, strict=True)):
                j = min(tick, len(q) - 1)
                done = j == len(q) - 1
                if done and tick - stride >= j:
                    continue
                env.data.qpos[:] = q[j]
                rig.vary(row["seed"], i, shifted=bool(i))
                views = env.frames(["top", "wrist"])
                x = 28 + i * 504
                for c, name in enumerate(("top", "wrist")):
                    view = views[name]
                    if j < len(hashes):
                        assert digest(view) == hashes[j, c], (i, j, name)
                        checked += 1
                    canvas.paste(
                        Image.fromarray(view).resize((480, 360)), (x, 154 + 370 * c)
                    )
                status = f"Такт {min(row['steps'], j)}"
                if done:
                    status = f"Собрано {sum(k['success'] for k in row['cells'])}/4"
                p.rectangle(
                    (x, 103, x + 479, 153),
                    fill=TEAL if done and row["success"] else TEXT,
                )
                p.text((x + 12, 114), row["command"], font=medium, fill="white")
                p.text((x + 467, 118), status, font=small, fill="white", anchor="ra")
            buf = canvas.tobytes()
            for _ in range(24 if tick == 0 else 56 if tick == end else 1):
                process.stdin.write(buf)
    finally:
        env.close()
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoder failed")
    print("verified images", checked)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    video(p.parse_args().output)
