"""U197. Replay all four withdrawal comparisons and display the observed movement."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from training.closed_video import RED, TEAL, TEXT
from training.unseen_disengagement_video import compare, render_pairs


def describe(j, now, t, shift, values, row):
    start = row["control"]["start"]
    if now < start:
        return ("Наблюдение и подход" if now < shift else "Попытка захвата"), TEXT
    peak = values[j][now, -1]
    return f"Максимальный сдвиг при отводе    {peak:.1f} мм", RED if peak > 35 else TEAL


def build(folder, cache, out):
    report = json.loads((folder / "summary.json").read_text())
    variants = ("u137", report["trained"])
    assert report["perturbation"] == 66 and len(report["rows"]) == 4

    def source(i, name):
        path = folder / f"{i:02}-{name}.npz"
        if name == "u137" and not path.is_file():
            path = folder.with_name("u184") / path.name
        row = report["rows"][i]["control" if name == "u137" else "trained"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["record_sha256"]
        with np.load(path) as a:
            assert len(a["observations"]) == row["frames"] == 235
            return a["observations"], a["hashes"], a["qpos"]

    if out is None:
        total = render_pairs(cache, variants, source)
        assert total == 3760
        return

    def load(i):
        row = report["rows"][i]
        starts = [row[k]["start"] for k in ("control", "trained")]
        assert starts[0] == starts[1]
        start = starts[0]
        row.update(index=i, identical_prefix=start)
        frames, values, commands = [], [], []
        for name, kind in zip(variants, ("control", "trained"), strict=True):
            obs, hashes, poses = source(i, name)
            selected = int(obs[0, 20])
            images = np.load(cache / f"{name}-{i}.npy", mmap_mode="r")
            assert len(images) == len(hashes) == 235
            for pair, checks in zip(images, hashes, strict=True):
                for image, expected in zip(pair, checks, strict=True):
                    assert hashlib.sha256(image.tobytes()).hexdigest() == expected
            xy = poses[:, 6:].reshape(-1, 4, 7)[:, selected, :2]
            distance = np.linalg.norm(xy - xy[start - 1], axis=1) * 1000
            distance[:start] = 0.0
            np.testing.assert_allclose(distance.max(), row[kind]["shift_mm"])
            frames.append(images)
            values.append(np.column_stack([obs, np.maximum.accumulate(distance)]))
            commands.append(obs[:start, 12:18])
        np.testing.assert_array_equal(*commands)
        return frames, values

    captions = (
        "U137     Исходная сеть",
        variants[1].upper() + "     После дообучения ACT",
    )
    compare(report, out, load, describe, captions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path)
    build(**vars(p.parse_args()))
