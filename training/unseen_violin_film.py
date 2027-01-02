"""Reproduce the two actual RGB streams and six outputs of U223/02 during recovery."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluate import checksum
from floating_scene import remove_tape
from pixel_render import PixelSim
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from training.closed_video import digest, encode, font
from training.unseen_correction_film import draw
from training.unseen_music_replay import WORK

START = 2912
PIXELS = Path("outputs/unseen/u279/violin.rgb")
RETRIES = [3061, 3254, 3462, 3658]
STOP = 4244


def render(row, ticks, q, action, raw, hashes):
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
        ids = [card["identity"] - 8 for card in row["cards"]]
        assert sorted(ids) == [0, 1, 2, 3]
        env.model.geom_matid[plates] = mats[ids]
        env.reset("scatter_0")
        RandomMount(env).vary(int(row["seed"]), row["index"])
        limits = env.model.actuator_ctrlrange[env._actuators].T
        np.testing.assert_array_equal(action, np.clip(raw[:-1].astype(float), *limits))
        with PIXELS.open("wb") as stream:
            for t in ticks:
                env.data.qpos[:] = q[t]
                mujoco.mj_forward(env.model, env.data)
                frames = env.frames(["top", "wrist"])
                for j, camera in enumerate(("top", "wrist")):
                    assert digest(frames[camera]) == hashes[t, j]
                    stream.write(frames[camera].tobytes())
        print("matched", 2 * len(ticks), "sensor frames", checksum(PIXELS), flush=True)
    finally:
        env.close()


def movie(output):
    (folder,) = Path("outputs/unseen/u223").glob("acceptance-*")
    row = json.loads((folder / "02.json").read_text())
    path = folder / "02.npz"
    assert row["command"] == "Собери скрипку." and row["index"] == 2 and row["success"]
    assert row["placed"] == [0, 1, 2, 3] and row["steps"] == STOP
    assert checksum(path) == row["trace_sha256"]
    assert [t for t, e, g in row["decisions"] if e == "retry"] == RETRIES
    assert row["decisions"][-1] == [STOP, "stop", None]
    with np.load(path) as log:
        q, action, raw, hashes, events, goals = [
            log[k] for k in ("qpos", "action", "raw", "sha256", "event", "goal")
        ]
    np.testing.assert_array_equal(
        goals[START:STOP], np.tile([0, 5, 0, 0], (STOP - START, 1))
    )
    assert np.flatnonzero(events == 2).tolist() == RETRIES and events[STOP] == 5
    order = np.argsort([c["part"] for c in row["cards"]])
    pos = q[:, 6:].reshape(-1, 4, 7)[:, order, :2]
    error = (
        np.linalg.norm(pos - np.array(row["site"]) - np.array(CELL_CENTERS), axis=2)
        * 1000
    )
    assert error[RETRIES, 1:].max() <= 2 and error[STOP].max() <= 2
    delta = {i: float(error[i, 0]) for i in [*RETRIES, STOP]}
    ticks = sorted(set(range(START, STOP, 4)) | set(delta))
    if output is None:
        render(row, ticks, q, action, raw, hashes)
        return
    frames = np.memmap(PIXELS, mode="r", dtype=np.uint8).reshape(
        len(ticks), 2, 240, 320, 3
    )
    fonts = (font(34, True), font(24, True), font(19), font(24))
    seen = 0
    process = encode(output, 1344, 890)
    try:
        for t, views in zip(ticks, frames, strict=True):
            for j, image in enumerate(views):
                assert digest(image) == hashes[t, j]
                seen += 1
            picture = draw(
                views,
                t,
                row,
                raw[t],
                action[t] if t < len(action) else None,
                delta,
                fonts,
                series="U223",
                caption="Три детали на месте. Сеть повторяет попытку взять последнюю деталь скрипки.",
                target="Цель   ·   верхняя левая часть скрипки",
            )
            for _ in range(45 if t in delta else 1):
                process.stdin.write(picture.tobytes())
    finally:
        process.stdin.close()
        result = process.wait()
    assert result == 0 and seen == len(ticks) * 2
    print(
        "verified views",
        seen,
        "retry distances",
        delta,
        "other parts max mm",
        error[RETRIES, 1:].max(),
        flush=True,
    )
    print(checksum(output), "passed True", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path)
    movie(p.parse_args().video)
