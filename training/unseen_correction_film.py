"""Illustrate a recorded retry from both cameras. The fitted networks never read this file."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from evaluate import checksum
from sim import CELL_CENTERS
from training.closed_mount import RandomMount
from training.closed_video import digest, encode, font

WHITE = "#f1f5fa"
FAINT = "#9aafbf"
NAVY = "#111d2a"
PANEL = "#1e3042"
MINT = "#63e0b2"
AMBER = "#ffd477"


def label(row, tick):
    changes = [line for line in row["decisions"] if line[0] <= tick]
    return changes[-1][1]


def draw(
    views,
    tick,
    row,
    raw,
    sent,
    delta,
    fonts,
    *,
    series="U195",
    caption=None,
    target=None,
    correction_at=None,
):
    image = Image.new("RGB", (1344, 890), NAVY)
    d = ImageDraw.Draw(image)
    big, medium, small, number = fonts

    def text(x, y, value, style=medium, color=WHITE):
        d.text((x, y), value, font=style, fill=color)

    text(24, 16, f"SO-101    /    «{row['command'].removesuffix('.')}»", big)
    text(
        26,
        65,
        caption
        or "Доступна одна часть из четырёх. Остальные кубики относятся к другому набору.",
        small,
        FAINT,
    )
    text(1056, 22, f"Такт  {tick:04d} / {row['steps']}", medium)
    text(1056, 61, f"MuJoCo    ·    {series} / {row['index']:02}", small, FAINT)
    for i, (frame, name) in enumerate(
        zip(views, ("Вид сверху   /   мозг", "Камера кисти   /   ACT"), strict=True)
    ):
        x = 24 + 656 * i
        text(x, 105, name, medium)
        image.paste(
            Image.fromarray(frame).resize((640, 480), Image.Resampling.BICUBIC),
            (x, 145),
        )
    p = tick / row["steps"]
    d.rectangle((24, 637, 1319, 641), PANEL)
    d.rectangle((24, 637, 24 + round(1295 * p), 641), MINT)
    state = label(row, tick)
    titles = {
        "start": "Первая попытка",
        "advance": "Переход к последней детали",
        "retry": "Мозг запросил повтор",
        "stop": "Мозг остановил руку",
    }
    color = AMBER if state == "retry" else MINT
    status = titles[state]
    if correction_at is not None and state == "advance" and tick >= correction_at:
        status = "Цель выбрана повторно"
        color = AMBER
    if series != "U195" and state == "retry":
        retries = sum(t <= tick and e == "retry" for t, e, _ in row["decisions"])
        status = f"Мозг запросил повтор {retries}"
    text(24, 656, status, medium, color)
    if tick in delta:
        metric = "Ошибка центра" if series == "U195" else "До центра ячейки"
        text(
            466,
            660,
            f"{metric} по журналу   {delta[tick]:.2f} мм     /     допуск 2 мм".replace(
                ".", ","
            ),
            medium,
        )
    else:
        text(466, 660, target or "Цель   ·   верхняя правая часть мяча", medium)
    d.rounded_rectangle((24, 709, 1319, 852), 12, PANEL)
    text(42, 723, "Углы в радианах", small, FAINT)
    text(42, 761, "Выход ACT", medium)
    text(42, 805, "В MuJoCo", medium)
    for j, title in enumerate(
        ["Основание", "Плечо", "Локоть", "Наклон", "Поворот", "Захват"]
    ):
        x = 254 + 174 * j
        text(x, 723, title, small, FAINT)
        text(x, 763, f"{raw[j]:+.5f}", number)
        text(x, 807, f"{sent[j]:+.5f}" if sent is not None else "—", number, MINT)
    text(
        25,
        859,
        "Показаны исходные кадры с шагом в четыре такта. На повторе и остановке видео приостановлено.",
        small,
        FAINT,
    )
    return image


def movie(scene, trace, output, pixels=None, cached=None):
    row = json.loads(trace.with_suffix(".json").read_text())
    assert checksum(trace) == row["trace_sha256"]
    assert (
        row["available"] == row["predicted"] == row["placed"] == [1] and row["success"]
    )
    assert row["command"] == "Собери мяч."
    assert [r[:2] for r in row["decisions"]] == [
        [0, "start"],
        [884, "retry"],
        [2339, "stop"],
    ]
    with np.load(trace) as log:
        q, action, raw, hashes, events = [
            log[k] for k in ("qpos", "action", "raw", "sha256", "event")
        ]
    (index,) = [x["body"] for x in row["cards"] if x["wanted"]]
    xy = q[:, 6:].reshape(-1, 4, 7)[:, index, :2]
    error = np.linalg.norm(xy - np.array(row["site"]) - CELL_CENTERS[1], axis=1) * 1000
    delta = {i: float(error[i]) for i in (884, 2339)}
    assert delta[884] > 2 and delta[2339] <= 2
    ticks = sorted(set(range(0, len(raw), 4)) | set(delta))
    if cached is None:
        from brain_act.neural import EVENTS
        from reference_scene import ReferenceSim, sources

        assert row["sources"] == sources(*scene)
        env = ReferenceSim(*scene, public=row["public_scene"])
        try:
            limits = env.model.actuator_ctrlrange[env._actuators].T
            np.testing.assert_array_equal(
                action, np.clip(raw[:-1].astype(float), *limits)
            )
            env.bind([c["identity"] for c in row["cards"]])
            rig = RandomMount(env)
            rig.vary(row["seed"], row["index"], shifted=True)
            with pixels.open("wb") as stream:
                for t in ticks:
                    env.data.qpos[:] = q[t]
                    mujoco.mj_forward(env.model, env.data)
                    views = list(env.frames(["top", "wrist"]).values())
                    for j, image in enumerate(views):
                        assert digest(image) == hashes[t, j], (t, j)
                        stream.write(image.tobytes())
                    if t == 0 or t in delta:
                        assert EVENTS[int(events[t])] == label(row, t)
        finally:
            env.close()
        print("matched", len(ticks) * 2, "RGB frames", checksum(pixels), flush=True)
        return
    frames = np.memmap(cached, dtype=np.uint8, mode="r").reshape(
        len(ticks), 2, 240, 320, 3
    )
    fonts = (font(34, True), font(24, True), font(19), font(24))
    seen = 0
    process = encode(output, 1344, 890)
    try:
        for t, views in zip(ticks, frames, strict=True):
            for j, image in enumerate(views):
                assert digest(image) == hashes[t, j], (t, j)
                seen += 1
            picture = draw(
                views,
                t,
                row,
                raw[t],
                action[t] if t < len(action) else None,
                delta,
                fonts,
            )
            for _ in range(50 if t in delta else 1):
                process.stdin.write(picture.tobytes())
        print(
            "checked",
            seen,
            "verified camera frames",
            len(ticks),
            "ticks",
            delta,
            flush=True,
        )
    finally:
        process.stdin.close()
        result = process.wait()
    assert result == 0 and seen == len(ticks) * 2
    print(checksum(output), "passed True", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kit", nargs=2, type=Path, required=True)
    p.add_argument("trace", type=Path)
    p.add_argument("video", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pixels", type=Path)
    group.add_argument("--cached", type=Path)
    args = p.parse_args()
    movie(args.kit, args.trace, args.video, args.pixels, args.cached)
