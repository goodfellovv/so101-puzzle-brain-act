"""U208. Five fixed-weight tasks with varied arm mounts and camera extrinsics."""

import argparse
import json
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw

from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font, read

STRIDE = 9


def film(path):
    from training.unseen_five import (
        FOLDER,
        LABELS,
        ShiftedKit,
        TrainingSim,
        cards,
        get_plan,
        prepare,
        record,
    )

    prepare()
    plan = get_plan()
    sets = cards()
    summary = json.loads((FOLDER / "verified.json").read_text())
    assert summary["replayed"] == 5 and summary["seed"] == plan["seed"]
    clips = []
    with path.open("wb") as buffer:
        for i, case in enumerate(plan["cases"]):
            env = TrainingSim()
            try:
                task = ShiftedKit(int(plan["seed"]), i, case)
                row = record(i, plan)
                assert task.setup(env, images=sets) == row["mount"]
                q, hashes = read(FOLDER / f"{i:02}.npz")
                end = len(q) - 1
                assert (
                    len(hashes) == row["steps"] + int(row["stopped"])
                    and end == row["steps"] + 30
                )
                frames = []
                for tick in [*range(0, len(hashes), STRIDE), end]:
                    env.data.qpos[:] = q[tick]
                    mujoco.mj_forward(env.model, env.data)
                    rgb = env.frames(["top"])["top"]
                    if tick < len(hashes) and digest(rgb) != hashes[tick, 0]:
                        raise ValueError(f"{i} at step {tick}")
                    frames.append([tick, buffer.tell()])
                    buffer.write(rgb.tobytes())
                print(i, len(frames) - 1, "matching pictures", flush=True)
                clips.append(dict(row, frames=frames, label=LABELS[task.kit]))
            finally:
                env.close()
    assert sum(c["success"] for c in clips) == summary["successes"]
    print("verified views", sum(len(c["frames"]) - 1 for c in clips))
    path.with_suffix(".json").write_text(json.dumps([summary, clips]))


def draw(path, dest):
    summary, clips = json.loads(path.with_suffix(".json").read_text())
    assert len(clips) == len({r["label"] for r in clips}) == 5
    width, height = 1592, 1032
    dark = "#14323A"
    muted = "#B3DCD7"
    cream = "#FFFDF8"
    initial = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(initial)
    title, head, label, small = font(32, True), font(23, True), font(19), font(17)
    large = font(74, True)
    pen.rectangle((0, 0, width - 1, 86), fill=dark)
    pen.text(
        (25, 8), "SO-101    /    Пять наборов в одной модели", font=title, fill=cream
    )
    pen.text(
        (25, 54),
        "MuJoCo     •     Установка руки и углы старта меняются     •     Верхняя камера     •     6×",
        font=label,
        fill=muted,
    )
    x, y = 1064, 556
    pen.rectangle((x, y, x + 503, y + 445), fill=dark)
    pen.text((x + 22, y + 21), "Самостоятельные сборки", font=head, fill=cream)
    for j, line in enumerate(
        [
            "Установки в симуляции",
            "Смещение основания до 3 мм по осям",
            "Поворот основания до 0,7°",
            "Начальные углы меняются до 1,2°",
            "Обе камеры и свет меняются",
        ]
    ):
        pen.text(
            (x + 22, y + 169 + j * 33),
            line,
            font=head if j == 0 else label,
            fill=cream if j == 0 else muted,
        )
    pen.text((x + 22, y + 366), "Seed", font=small, fill=muted)
    pen.text((x + 22, y + 391), summary["seed"], font=small, fill=cream)
    last = max(c["frames"][-1][0] for c in clips)
    if dest.exists():
        raise FileExistsError(dest)
    pipe = encode(dest, width, height)
    try:
        with path.open("rb") as buf:
            for tick in [*range(0, last, STRIDE), last]:
                image = initial.copy()
                p = ImageDraw.Draw(image)
                complete = 0
                wins = 0
                p.text(
                    (width - 26, 25),
                    f"Такт {tick:04d} / {last}",
                    anchor="ra",
                    font=head,
                    fill=cream,
                )
                for i, row in enumerate(clips):
                    px, py = 16 + 524 * (i % 3), 101 + 455 * (i // 3)
                    finished = tick >= row["frames"][-1][0]
                    complete += int(finished)
                    wins += int(finished and row["success"])
                    _, at = next(t for t in reversed(row["frames"]) if t[0] <= tick)
                    buf.seek(at)
                    pic = Image.frombytes("RGB", (320, 240), buf.read(320 * 240 * 3))
                    image.paste(pic.resize((504, 378)), (px, py + 68))
                    hue = (TEAL if row["success"] else RED) if finished else TEXT
                    p.rectangle((px, py, px + 503, py + 67), fill=hue)
                    p.text(
                        (px + 12, py + 4),
                        row["command"].rstrip("."),
                        font=head,
                        fill=cream,
                    )
                    p.text(
                        (px + 492, py + 8),
                        row["label"],
                        anchor="ra",
                        font=small,
                        fill=cream,
                    )
                    ax, ay = row["mount"]["base_mm"]
                    desc = f"Основание    {ax:+.2f}, {ay:+.2f} мм     {row['mount']['yaw_deg']:+.2f}°"
                    if finished:
                        desc = f"На месте {len(row['placed'])}/4      STOP {'✓' if row['stopped'] else '×'}      Команд {row['steps']}"
                    p.text((px + 12, py + 39), desc, font=small, fill=cream)
                p.text((x + 20, y + 59), f"{wins} / 5", font=large, fill=cream)
                p.text(
                    (x + 287, y + 113),
                    f"Завершено {complete}/5",
                    font=label,
                    fill=muted,
                )
                p.rectangle((16, 1015, 1570, 1020), fill="#CCD9D0")
                p.rectangle((16, 1015, 16 + int(1554 * tick / last), 1020), fill=TEAL)
                payload = image.tobytes()
                for _ in range(60 if tick == last else 1):
                    pipe.stdin.write(payload)
    finally:
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Movie encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--render", type=Path)
    args = p.parse_args()
    if args.render:
        draw(args.cache, args.render)
    else:
        film(args.cache)
