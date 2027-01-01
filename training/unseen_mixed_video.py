"""Film every supplemental trial, in a matrix of number needed and target kit."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font, read

STRIDE = 9


def film(path):
    from training.unseen_mixed_task import (
        FOLDER,
        MixedTask,
        RandomMount,
        TrainingSim,
        get_plan,
        load_result,
        pictures,
        prepare,
    )

    prepare()
    plan = get_plan()
    seed = int(plan["seed"])
    cards = pictures(plan)
    verdict = json.loads((FOLDER / "verified.json").read_text())
    assert verdict["replayed"] == 12 and verdict["seed"] == str(seed)
    rows = []
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        with path.open("wb") as buffer:
            for i, case in enumerate(plan["cases"]):
                task = MixedTask(seed, i, case)
                row = load_result(i, case, seed)
                task.bind(env, cards)
                q, hashes = read(FOLDER / f"{i:02}.npz")
                end = len(q) - 1
                assert (
                    len(hashes) == row["steps"] + int(row["stopped"])
                    and end == row["steps"] + 30
                )
                frames = []
                for tick in [*range(0, len(hashes), STRIDE), end]:
                    env.data.qpos[:] = q[tick]
                    rig.vary(seed, i, shifted=True)
                    rgb = env.frames(["top"])["top"]
                    if tick < len(hashes) and digest(rgb) != hashes[tick, 0]:
                        raise ValueError(f"Trial {i}, top frame {tick} mismatch")
                    assert rgb.shape == (240, 320, 3)
                    frames.append([tick, buffer.tell()])
                    buffer.write(rgb.tobytes())
                print(i, len(frames) - 1, "matching pictures", flush=True)
                rows.append(dict(row, frames=frames))
    finally:
        env.close()
    assert sum(r["success"] for r in rows) == verdict["successes"]
    print("verified views", sum(len(t["frames"]) - 1 for t in rows), flush=True)
    path.with_suffix(".json").write_text(json.dumps([verdict, rows]))


def draw(path, dest):
    verdict, rows = json.loads(path.with_suffix(".json").read_text())
    w, h = 368, 276
    width, height = 1536, 1110
    base = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(base)
    pen.rectangle((0, 0, width - 1, 86), fill=TEXT)
    pen.text(
        (22, 9),
        "SO-101    /    Сборка доступной части рисунка",
        font=font(29, True),
        fill="white",
    )
    pen.text(
        (22, 51),
        "MuJoCo     •     Одна пара сетей для четырёх наборов     •     Сверху вниз нужны 1, 2 и 3 кубика     •     6×",
        font=font(18),
        fill="#A0E9DA",
    )
    pen.text(
        (22, height - 32),
        "Зелёный цвет означает успех по всем критериям. Любое нарушение, включая сдвиг постороннего кубика, отмечено красным.",
        font=font(18),
        fill=TEXT,
    )
    final = max(r["frames"][-1][0] for r in rows)
    topfont, caption, small = font(23, True), font(17, True), font(15)
    status = ["фрукты", "сказки", "овощи", "собаки"]
    assert {(r["count"], r["case"][0]) for r in rows} == {
        (k, i) for k in range(1, 4) for i in range(4)
    }
    process = encode(dest, width, height)
    try:
        with path.open("rb") as buf:
            for tick in [*range(0, final, STRIDE), final]:
                image = base.copy()
                p = ImageDraw.Draw(image)
                title = (
                    f"Успех    {verdict['successes']} / 12"
                    if tick == final
                    else f"Такт    {tick}"
                )
                p.text((width - 20, 19), title, anchor="ra", font=topfont, fill="white")
                for row in rows:
                    kit, other, _face, n = row["case"]
                    x, y = 14 + 380 * kit, 97 + 325 * (n - 1)
                    done = tick >= row["frames"][-1][0]
                    _j, offset = next(
                        item for item in reversed(row["frames"]) if item[0] <= tick
                    )
                    buf.seek(offset)
                    rgb = Image.frombytes("RGB", (320, 240), buf.read(320 * 240 * 3))
                    image.paste(rgb.resize((w, h)), (x, y + 41))
                    color = (TEAL if row["success"] else RED) if done else TEXT
                    p.rectangle((x, y, x + w - 1, y + 40), fill=color)
                    p.text(
                        (x + 8, y + 1),
                        row["command"].rstrip("."),
                        font=caption,
                        fill="white",
                    )
                    p.text(
                        (x + w - 8, y + 1),
                        f"Нужно   {n} / 4",
                        anchor="ra",
                        font=caption,
                        fill="white",
                    )
                    if done:
                        counted = (
                            row["predicted"] == row["available"] and row["number"] == n
                        )
                        info = f"Состав {'✓' if counted else '×'}    На месте {len(row['placed'])}/{n}    Чужие {'✓' if row['others_untouched'] else '×'}    STOP {'✓' if row['stopped'] else '×'}"
                    else:
                        info = f"Посторонний набор · {status[other]}     Опыт {row['index'] + 1}"
                    p.text((x + 8, y + 21), info, font=small, fill="white")
                data = image.tobytes()
                for _ in range(60 if tick == final else 1):
                    process.stdin.write(data)
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Movie encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--render", type=Path)
    cfg = p.parse_args()
    if cfg.render:
        draw(cfg.cache, cfg.render)
    else:
        film(cfg.cache)
