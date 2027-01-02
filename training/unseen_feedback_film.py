"""Re-render the U352 penguin corrections offline. All overlays come from frozen logs."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import checksum
from library_series import VARIETY, kit_at
from reference_scene import ReferenceSim, sources
from sim import CELL_CENTERS
from training.closed_mount import RandomMount
from training.closed_video import digest, encode, font
from training.unseen_correction_film import draw


def illustrate(folder, output):
    plan = json.loads((folder / "plan.json").read_text())
    row = json.loads((folder / "02.json").read_text())
    trace = folder / "02.npz"
    assert plan["distribution"] == VARIETY and row["index"] == 2
    assert checksum(trace) == row["trace_sha256"] and row["success"]
    assert row["command"] == "Собери пингвина." and row["stopped"]
    box = kit_at(plan, 2)
    assert row["sources"] == sources(*box)
    with np.load(trace, allow_pickle=False) as data:
        poses, hashes, raw, sent, goals = (
            data[key] for key in ("qpos", "sha256", "raw", "action", "goal")
        )
    stop = len(sent)
    assert len(raw) == len(hashes) == stop + 1 and stop == row["steps"] == 4520
    start = 3499
    decisions = [t for t, _, _ in row["decisions"] if t >= start]
    assert decisions == [3499, 3840, 4179, 4520]
    ticks = sorted(set(range(start - 120, stop, 4)) | set(decisions))
    # Post-hoc distances in the table plane. No quantities here enter a network.
    ids = np.argsort([card["part"] for card in row["cards"]])
    pieces = poses[:, 6:].reshape(-1, 4, 7)[:, ids, :2]
    targets = np.asarray(CELL_CENTERS) + row["site"]
    d = np.linalg.norm(pieces - targets, axis=-1) * 1000
    np.testing.assert_allclose(
        d[-1], [row["cards"][i]["center_mm"] for i in ids], atol=1e-5
    )
    for t in decisions:
        print("journal", t, "errors_mm", d[t].round(5).tolist(), flush=True)
    env = ReferenceSim(*box, public=True)
    fonts = font(34, True), font(24, True), font(19), font(24)
    count = 0
    try:
        limits = env.model.actuator_ctrlrange[env._actuators].T
        np.testing.assert_array_equal(sent, np.clip(raw[:stop].astype(float), *limits))
        env.bind([x["identity"] for x in row["cards"]])
        rig = RandomMount(env)
        process = encode(output, 1344, 890)
        try:
            for t in ticks:
                env.data.qpos[:] = poses[t]
                rig.vary(row["seed"], 2, shifted=True)
                frames = env.frames(["top", "wrist"])
                views = [frames[k] for k in ("top", "wrist")]
                assert [digest(a) for a in views] == hashes[t].tolist(), t
                delta = {}
                if t == stop:
                    caption = "Все четыре части в допуске. На такте STOP новая команда в приводы не отправляется."
                else:
                    part = goals[t, 0]
                    name = {1: "верхняя правая", 2: "нижняя левая"}[part]
                    caption = f"Цель  ·  {name} часть. Расстояния рассчитаны после опыта по журналу."
                    delta[t] = float(d[t, part])
                target = f"Наибольшая ошибка центра   ·   {d[t].max():.2f} мм".replace(
                    ".", ","
                )
                image = draw(
                    views,
                    t,
                    row,
                    raw[t],
                    sent[t] if t < stop else None,
                    delta,
                    fonts,
                    series="U352",
                    caption=caption,
                    target=target,
                    correction_at=start,
                )
                for _ in range(60 if t == stop else 36 if t in decisions else 1):
                    process.stdin.write(image.tobytes())
                    count += 1
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Encoder failed")
    finally:
        env.close()
    print(
        "verified views", 2 * len(ticks), "frames", count, checksum(output), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    illustrate(args.folder, args.output)
