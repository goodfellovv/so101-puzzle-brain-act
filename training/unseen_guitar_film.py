"""U316. Compare both sets of recorded cameras and controls, without running a policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evaluate import checksum
from sim import CUBES
from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font
from training.unseen_music_replay import ROOT, WORK

RETRY, CHANGE, STOP, LAST = 4058, 4112, 4403, 4999
TICKS = sorted(set(range(3950, LAST + 1, 3)) | {RETRY, CHANGE, STOP, LAST})
SHAPE = (2, 240, 320, 3)
SIZE = (1600, 788)


def sources():
    (old,) = Path("outputs/unseen/u223").glob("acceptance-*")
    new = Path("outputs/unseen/u284")
    audit = json.loads((new / "comparison.json").read_text())
    assert audit["passed"] and audit["first_difference"] == CHANGE
    for folder, limit, key in [(old, LAST, "original"), (new, STOP, "updated")]:
        row = json.loads((folder / "06.json").read_text())
        trace = folder / "06.npz"
        assert checksum(trace) == row["trace_sha256"] == audit[key]
        assert row["command"] == "Собери гитару." and row["index"] == 6
        with np.load(trace) as z:
            fields = {k: z[k] for k in ("qpos", "action", "raw", "sha256", "event")}
        assert fields["event"][RETRY] == 2 and len(fields["sha256"]) == limit + 1
        assert row["success"] == row["stopped"] == (limit == STOP)
        assert len(row["placed"]) == (4 if limit == STOP else 0)
        ticks = [t for t in TICKS if t <= limit]
        yield row, fields, ticks, ROOT / f"guitar-{key}.rgb"


def render():
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from training.closed_mount import RandomMount

    env = PixelSim(path=WORK / "scene.xml")
    try:
        remove_tape(env)
        plates = np.array(
            [
                [env.model.geom(f"{cube}_face_{f}").id for f in range(6)]
                for cube in CUBES
            ]
        )
        mats = np.array(
            [env.model.material(f"custom_{j}").id for j in range(24)]
        ).reshape(4, 6)
        rig = RandomMount(env)
        for row, fields, ticks, path in sources():
            ids = [card["identity"] - 8 for card in row["cards"]]
            assert sorted(ids) == [0, 1, 2, 3]
            env.model.geom_matid[plates] = mats[ids]
            env.reset("scatter_0")
            rig.vary(int(row["seed"]), row["index"])
            limits = env.model.actuator_ctrlrange[env._actuators].T
            u = fields["action"]
            np.testing.assert_array_equal(
                u, np.clip(fields["raw"][: len(u)].astype(float), *limits)
            )
            with path.open("wb") as stream:
                for t in ticks:
                    env.data.qpos[:] = fields["qpos"][t]
                    mujoco.mj_forward(env.model, env.data)
                    views = env.frames(["top", "wrist"])
                    for j, camera in enumerate(("top", "wrist")):
                        assert digest(views[camera]) == fields["sha256"][t, j], t
                        stream.write(views[camera].tobytes())
            print(path, "matched", 2 * len(ticks), checksum(path), flush=True)
    finally:
        env.close()


def frames():
    for row, record, ticks, cache in sources():
        assert cache.stat().st_size == len(ticks) * np.prod(SHAPE)
        yield (
            row,
            record,
            ticks,
            np.memmap(cache, dtype=np.uint8, mode="r", shape=(len(ticks), *SHAPE)),
        )


def draw(data, k, fonts):
    title, sub, normal, small, commands = fonts
    tick = TICKS[k]
    image = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, SIZE[0], 106), fill=TEXT)
    d.text((34, 16), "SO-101    /    «Собери гитару»", font=title, fill="white")
    d.text(
        (36, 65),
        "Одна раскладка   ·   повтор U223/06 в MuJoCo   ·   две версии ACT",
        font=normal,
        fill="#BAD9D3",
    )
    d.text((1565, 32), "Такт  " + str(tick), font=title, fill="white", anchor="ra")
    for j, (row, z, ticks, views) in enumerate(data):
        i = min(k, len(ticks) - 1)
        t = ticks[i]
        accent = TEAL if j else RED
        x = 26 + j * 790
        d.rounded_rectangle((x, 122, x + 756, 649), radius=16, fill="white")
        d.text(
            (x + 14, 138),
            ["U223    Первое исполнение", "U284    ACT с коррекцией"][j],
            font=sub,
            fill=accent,
        )
        stop = j and t == STOP
        label = "STOP   ·   4403" if stop else f"Такт {t}"
        d.text((x + 740, 142), label, font=normal, fill=accent, anchor="ra")
        for a, name in enumerate(("Верхняя камера", "Камера кисти")):
            rgb = views[i, a]
            assert digest(rgb) == z["sha256"][t, a]
            left = x + 14 + 368 * a
            d.text((left, 191), name, font=small, fill=TEXT)
            image.paste(
                Image.fromarray(rgb).resize((360, 270), Image.Resampling.BICUBIC),
                (left, 223),
            )
        if stop:
            caption = "4 из 4   ·   рука остановлена сетью"
            info = "Последний кадр. Новых команд нет."
        else:
            caption = "Команда приводам, рад"
            info = "   ".join(f"{r:+.4f}" for r in z["action"][t])
        d.text((x + 15, 512), caption, font=normal, fill=accent)
        d.text((x + 15, 554), info, font=commands, fill=TEXT)
        if tick == LAST:
            foot = ["0 из 4   ·   лимит 5000 команд", "4 из 4   ·   4403 команды"][j]
        else:
            foot = (
                "Кадр остановки"
                if stop
                else "Цель "
                + str(
                    1
                    + next(
                        g[0] for a, _, g in reversed(row["decisions"]) if a <= t and g
                    )
                )
                + " из 4"
            )
        d.text((x + 15, 603), foot, font=small, fill=accent)
    message = (
        "Обе версии устанавливают последнюю часть гитары."
        if tick < RETRY
        else "Такт 4058. Мозг ещё раз запросил ту же деталь."
        if tick < CHANGE
        else "Такт 4112. Впервые различаются команды при одинаковых кадрах."
        if tick == CHANGE
        else "Слева повторный захват, справа короткая поправка."
        if tick < STOP
        else "Справа сеть завершила сборку. Слева попытки продолжаются."
        if tick < LAST
        else "Диагностический повтор. Исходная оценка U223 сохраняется."
    )
    d.text((35, 674), message, font=sub, fill=TEXT)
    d.text(
        (36, 731),
        "На экране кадры двух прогонов. Кадры и команды сверены по журналам.",
        font=small,
        fill=TEAL,
    )
    return image


def video(path):
    data = list(frames())
    left, right = [r[1] for r in data]
    for key, limit in [("sha256", CHANGE + 1), ("action", CHANGE), ("raw", CHANGE)]:
        np.testing.assert_array_equal(left[key][:limit], right[key][:limit])
    assert np.abs(left["action"][CHANGE] - right["action"][CHANGE]).max() > 0.16
    fonts = font(36, True), font(27, True), font(22), font(20), font(23)
    count = 0
    p = encode(path, *SIZE)
    try:
        for i, t in enumerate(TICKS):
            rgb = draw(data, i, fonts).tobytes()
            for _ in range({RETRY: 34, CHANGE: 62, STOP: 38, LAST: 65}.get(t, 1)):
                p.stdin.write(rgb)
                count += 1
    finally:
        p.stdin.close()
        rc = p.wait()
    assert rc == 0
    print(
        "verified",
        sum(len(r[2]) * 2 for r in data),
        "encoded",
        count,
        checksum(path),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path)
    target = p.parse_args().video
    if target is None:
        render()
    else:
        video(target)
