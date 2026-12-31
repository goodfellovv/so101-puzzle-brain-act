"""Side-by-side sensor views of the control and the fixed external intervention."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from evaluate import checksum
from training.closed_mount import RandomMount
from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font, read
from training.paired_return import FOLDER, REFERENCE
from trio_scene import TrioSim


def render(output, folder=FOLDER, reference=REFERENCE, label="K62"):
    files = (reference, folder / "01.npz")
    rows = [json.loads(p.with_suffix(".json").read_text()) for p in files]
    plan = json.loads((folder / "intervention.json").read_text())
    check = json.loads((folder / "verified.json").read_text())
    for path, row in zip(files, rows, strict=True):
        if checksum(path) != row["trace_sha256"]:
            raise ValueError("Recording changed")
    records = [read(p) for p in files]
    last = max(len(q) - 1 for q, _ in records)
    canvas = Image.new("RGB", (1024, 964), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.rectangle((0, 0, 1024, 94), fill=TEXT)
    title, body, small = font(30, True), font(20, True), font(17)
    pen.text(
        (22, 12),
        "SO-101    /    «Собери хаски»    /    Две подходящие части",
        font=title,
        fill="white",
    )
    pen.text(
        (23, 58),
        f"{label}    ·    MuJoCo    ·    Слева камера сверху, справа с кисти    ·    Seed 841610    ·    4×",
        font=small,
        fill="#9BE2D3",
    )
    at = plan["at"]
    pen.text(
        (22, 924),
        f"На такте {at} в нижней сцене кубик вернули на {plan['distance_mm']:.1f} мм назад. Сети видят только новые кадры и углы.",
        font=small,
        fill=TEXT,
    )
    sim = TrioSim()
    rig = RandomMount(sim)
    process = encode(output, *canvas.size)
    matched = 0
    try:
        ticks = sorted(
            {*range(0, last, 6), last, at - 1, at, *check["requested_again"]}
        )
        for tick in ticks:
            for i, ((q, hashes), r) in enumerate(zip(records, rows, strict=True)):
                j = min(tick, len(q) - 1)
                done = j == len(q) - 1
                y = 108 + i * 404
                status = "Без вмешательства" if i == 0 else "Повтор с внешним смещением"
                color = TEXT
                if i and tick >= at:
                    status = "Установленная часть убрана"
                    color = "#A25B08"
                    if any(t <= tick for t in check["requested_again"]):
                        status = "Мозг снова запросил убранную часть"
                        color = "#155C89"
                if done:
                    color = TEAL if r["success"] else RED
                    status = (
                        ("Контроль" if not i else "После смещения")
                        + "    ·    "
                        + ("Зачёт" if r["success"] else "Не зачтено")
                    )
                pen.rectangle((22, y, 1001, y + 36), fill=color)
                pen.text((35, y + 18), status, font=body, fill="white", anchor="lm")
                right = (
                    ("STOP" if r["stopped"] else "Лимит")
                    + f"    ·    {len(r['placed'])}/2"
                    if done
                    else f"Такт {min(j, r['steps'])}"
                )
                pen.text((983, y + 18), right, font=body, fill="white", anchor="rm")
                sim.bind([card["identity"] for card in r["cards"]])
                sim.data.qpos[:] = q[j]
                rig.vary(r["seed"], r["index"], shifted=True)
                for c, pixels in enumerate(sim.frames(["top", "wrist"]).values()):
                    if j < len(hashes):
                        if digest(pixels) != hashes[j, c]:
                            raise ValueError((i, j, c))
                        matched += 1
                    canvas.paste(
                        Image.fromarray(pixels).resize((488, 366)),
                        (22 + c * 492, y + 37),
                    )
            repeats = 55 if tick == last else 18 if tick in (at - 1, at) else 1
            buffer = canvas.tobytes()
            for _ in range(repeats):
                process.stdin.write(buffer)
    finally:
        sim.close()
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoder failed")
    print(output, matched, "hashes matched")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    render(cli.parse_args().output)
