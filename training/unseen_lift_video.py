"""Reproduce the overhead observations for all U147 attempts, in schedule order."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from training.closed_video import PAPER, RED, TEAL, TEXT, encode, font


def capture(cache, record):
    from brain_act.neural import EVENTS
    from evaluate import checksum
    from library_scene import COMMANDS
    from training.unseen_mixed_lift import (
        CARDS,
        OUT,
        RandomMount,
        TrainingSim,
        encode_image,
        prepare,
        setup,
        substitute,
        tiles,
    )

    prepare()
    names = COMMANDS + tuple(c for _, p in CARDS for _, c in json.loads(p.read_text()))
    cards = [tiles(k) for k in range(4)]
    env = TrainingSim()
    offsets = []
    seed = int(record["seed"])
    count = 0
    try:
        rig = RandomMount(env)
        for i, (case, row) in enumerate(
            zip(record["cases"], record["trials"], strict=True)
        ):
            target, other, face, n = case
            assert row["kit"] == target and row["face"] == face
            row["caption"] = names[6 * target + face]
            if not i % 2:
                for slot, key in enumerate((target, other)):
                    substitute(env, slot, key, lambda k, f, side: cards[k][:, f])
            path = OUT / f"{i:02d}.npz"
            assert checksum(path) == row["trace_sha256"]
            ids, _ = setup(env, rig, seed, i, n)
            assert ids.tolist() == row["ids"]
            with np.load(path) as trace:
                obs, hashes = trace["obs"], trace["hashes"]
            frames = {}
            for tick, x in enumerate(obs):
                np.testing.assert_array_equal(
                    env.data.qpos[:6].astype(np.float32), x[:6]
                )
                if tick % 4 == 0 or tick == len(obs) - 1:
                    rgb = env.frames(["top"])["top"]
                    assert encode_image(rgb) == hashes[tick, 0]
                    frames[tick] = cache.tell()
                    cache.write(Image.fromarray(rgb).resize((320, 240)).tobytes())
                    count += 1
                if EVENTS[int(x[18])] != "stop":
                    env.step(x[12:18], render=False, telemetry=False)
            offsets.append(frames)
            print(i, "matches", len(frames), flush=True)
    finally:
        env.close()
    print("verified top frames", count, flush=True)
    return offsets


def montage(cache, record, offsets, dest):
    rows = record["trials"]
    assert len(rows) == len(offsets) == 24
    ticks = sorted({t for frames in offsets for t in frames})
    width, height = 1920, 1216
    proc = encode(dest, width, height)
    title, legend, caption = font(31, True), font(21), font(17, True)
    base = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(base)
    draw.text(
        (22, 12),
        "SO-101    /    Первый захват по каждой из 24 команд",
        font=title,
        fill=TEXT,
    )
    draw.text(
        (22, 59),
        "MuJoCo     •     Фрукты, сказки, овощи и собаки     •     На столе от 1 до 4 нужных деталей     •     Одна модель U146",
        fill=TEXT,
        font=legend,
    )
    draw.text(
        (22, 1174),
        "Успех   —   нужный кубик выше 55 мм в захвате 3 такта подряд, все остальные ниже 45 мм. Оранжевый цвет означает сдвиг чужой детали.",
        font=legend,
        fill=TEXT,
    )
    try:
        for tick in ticks:
            end = tick == ticks[-1]
            canvas = base.copy()
            d = ImageDraw.Draw(canvas)
            label = (
                f"Захват подтверждён     {sum(record['scores'])} / 24"
                if end
                else f"Такт    {tick + 1} / {ticks[-1] + 1}"
            )
            d.text(
                (width - 20, 32),
                label,
                font=title,
                anchor="ra",
                fill=TEAL if end else TEXT,
            )
            for i, (row, frames) in enumerate(zip(rows, offsets, strict=True)):
                j = max(k for k in frames if k <= tick)
                cache.seek(frames[j])
                x, y = 320 * (i % 6), 96 + 268 * (i // 6)
                done = tick >= max(frames)
                color = (TEAL if row["success"] else RED) if done else TEXT
                status = "Взят" if row["success"] else "Ошибка"
                if done and not row["untouched"] and row["success"]:
                    color = "#904B08"
                    status = "Взят, сдвиг"
                d.rectangle((x, y, x + 319, y + 27), fill=color)
                d.text(
                    (x + 10, y + 3),
                    row["caption"].rstrip("."),
                    font=caption,
                    fill="white",
                )
                d.text(
                    (x + 309, y + 3),
                    status if done else f"{len(row['truth'])} из 4",
                    font=caption,
                    fill="white",
                    anchor="ra",
                )
                canvas.paste(
                    Image.frombytes("RGB", (320, 240), cache.read(320 * 240 * 3)),
                    (x, y + 28),
                )
            data = canvas.tobytes()
            for _ in range(56 if end else 4):
                proc.stdin.write(data)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--render", type=Path)
    opt = p.parse_args()
    record = json.loads(Path("experiments/unseen/results/u147-check.json").read_text())
    metadata = opt.cache.with_suffix(".json")
    if opt.render is None:
        with opt.cache.open("wb") as cache:
            frames = capture(cache, record)
        metadata.write_text(json.dumps([frames, record]))
    else:
        saved, previous = json.loads(metadata.read_text())
        for row, captioned in zip(record["trials"], previous["trials"], strict=True):
            row["caption"] = captioned["caption"]
        assert previous == record
        offsets = [{int(t): n for t, n in entry.items()} for entry in saved]
        with opt.cache.open("rb") as cache:
            montage(cache, record, offsets, opt.render)
