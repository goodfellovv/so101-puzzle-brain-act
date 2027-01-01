"""Re-render all U101 interventions, verify sensor evidence, and compare side by side."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font

VARIANTS = ("u78", "u99")


def replay(folder, cache):
    def source(i, name):
        with np.load(folder / f"{name}-{i}.npz") as z:
            return z["obs"], z["hashes"], None

    return render_pairs(cache, VARIANTS, source)


def render_pairs(cache, variants, source):
    import mujoco

    from training.closed_mount import RandomMount
    from training.trio_sources import TrainingSim
    from training.unseen_disengagement import PRINT, STEP, setup

    env = TrainingSim()
    cache.mkdir(exist_ok=True, parents=True)
    total = 0
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        from sim import CUBES

        for i in range(4):
            for name in variants:
                base = f"{name}-{i}"
                rows, hashes, poses = source(i, name)
                yaw = setup(env, rig, i)
                selected = int(rows[0, 20])
                target = cache / (base + ".npy")
                frames = np.lib.format.open_memmap(
                    target, "w+", dtype=np.uint8, shape=(len(rows), 2, 240, 320, 3)
                )
                for t, r in enumerate(rows):
                    if t == STEP:
                        a = yaw[selected]
                        shift = 0.019 * (-1) ** i * np.array([-np.sin(a), np.cos(a)])
                        env.data.joint(CUBES[selected] + "_free").qpos[:2] += shift
                        mujoco.mj_forward(env.model, env.data)
                    data = env.frames(["top", "wrist"])
                    np.testing.assert_array_equal(
                        env.data.qpos[env._joint_qpos].astype(np.float32), r[:6]
                    )
                    for j, key in enumerate(["top", "wrist"]):
                        if digest(data[key]) != hashes[t, j]:
                            raise ValueError(f"{base} {key} {t}")
                        frames[t, j] = data[key]
                        total += 1
                    env.step(r[12:18], render=False, telemetry=False)
                    if poses is not None:
                        np.testing.assert_array_equal(env.data.qpos, poses[t])
                del frames
                print(base, len(rows), "checked", total, flush=True)
    finally:
        env.close()
    return total


def status(j, now, t, shift, values, row):
    state, colour = "Наблюдение и подход", TEXT
    if t >= shift:
        state = "Попытка захвата"
    if values[j][now, 19] == 8:
        state, colour = "Сеть выбрала отвод кисти", TEAL
    elif (
        values[j][: now + 1, 19].max() >= 8
        and j
        and any(v <= now for v, _ in row["next_move"])
    ):
        state, colour = "Мозг пересмотрел цель", TEAL
    elif t > 190 and row["stalled"] and j == 0:
        state, colour = "Кисть остаётся заблокированной", RED
    elif values[j][: now + 1, 22].max() > 0.055:
        state, colour = "Кубик поднят", TEAL
    return state, colour


def movie(folder, cache, out):
    info = json.loads((folder / "summary.json").read_text())

    def load(i):
        frames = [np.load(cache / f"{v}-{i}.npy", mmap_mode="r") for v in VARIANTS]
        values = [np.load(folder / f"{v}-{i}.npz")["obs"] for v in VARIANTS]
        return frames, values

    compare(
        info,
        out,
        load,
        status,
        ("U78     Исходная сеть", "U99     С памятью сопротивления"),
    )


def compare(info, out, load, describe, captions):
    shift = info["perturbation"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    process = encode(out, 1600, 790)
    title, head, label, body, small = (
        font(33, True),
        font(27, True),
        font(21, True),
        font(20),
        font(17),
    )
    try:
        for i, row in enumerate(info["rows"]):
            frames, values = load(i)
            length = max(map(len, frames))
            assert row["index"] == i
            for t in range(length):
                picture = Image.new("RGB", (1600, 790), PAPER)
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, 1600, 110), fill=TEXT)
                draw.text(
                    (40, 19),
                    "SO-101    /    Реакция на сдвиг кубика",
                    font=title,
                    fill="white",
                )
                draw.text(
                    (40, 66),
                    "MuJoCo    •    Парная диагностика захвата с внешним вмешательством    •    Обе камеры",
                    font=body,
                    fill="#A6D8CA",
                )
                draw.text(
                    (1560, 26),
                    f"Пара {i + 1} / 4",
                    anchor="ra",
                    font=head,
                    fill="white",
                )
                draw.text(
                    (1560, 66),
                    f"Такт {t:03d} / {length - 1}",
                    anchor="ra",
                    font=body,
                    fill="#A6D8CA",
                )
                for j, caption in enumerate(captions):
                    left = 35 + 790 * j
                    accent = (TEXT, TEAL)[j]
                    draw.text((left, 136), caption, font=head, fill=accent)
                    now = min(t, len(frames[j]) - 1)
                    top, wrist = frames[j][now]
                    draw.text((left, 185), "Верхняя камера", font=small, fill=TEXT)
                    draw.text((left + 451, 185), "Камера кисти", font=small, fill=TEXT)
                    picture.paste(Image.fromarray(top).resize((432, 324)), (left, 214))
                    picture.paste(
                        Image.fromarray(wrist).resize((284, 213)), (left + 451, 214)
                    )
                    z = values[j][now, 21] * 1000
                    draw.text((left + 451, 445), "Высота захвата", font=body, fill=TEXT)
                    draw.text((left + 451, 480), f"{z:.0f} мм", font=title, fill=accent)
                    state, colour = describe(j, now, t, shift, values, row)
                    draw.text((left, 566), state, font=label, fill=colour)
                gap = row["identical_prefix"]
                draw.rounded_rectangle((36, 624, 1564, 739), radius=15, fill="#E1E9E0")
                text = "Одинаковые раскладки и команды до вмешательства"
                if t >= shift:
                    text = f"Такт {shift}    •    Симулятор однократно сдвинул выбранный кубик на 19 мм"
                draw.text(
                    (60, 638),
                    text,
                    font=label,
                    fill=RED if shift <= t < shift + 23 else TEXT,
                )
                draw.text(
                    (60, 682),
                    f"Совпали первые {gap} команд. Для обеих камер проверены хеши всех кадров.",
                    font=body,
                    fill=TEXT,
                )
                draw.rectangle((36, 756, 1564, 764), fill="#C7D6D3")
                draw.rectangle(
                    (36, 756, 36 + int(1528 * t / (length - 1)), 764), fill=TEAL
                )
                marker = 36 + int(1528 * shift / (length - 1))
                draw.rectangle((marker - 2, 751, marker + 2, 769), fill=RED)
                copies = 18 if t in (shift, length - 1) else 1
                frame = picture.tobytes()
                for _ in range(copies):
                    process.stdin.write(frame)
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Video encoding failed")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        movie(args.folder, args.cache, args.out)
    else:
        replay(args.folder, args.cache)
