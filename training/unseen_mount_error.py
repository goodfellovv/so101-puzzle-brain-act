"""U302. Frozen trial endpoints in world and mounting coordinates, audit only."""

import json
from pathlib import Path

import numpy as np

from evaluate import checksum
from sim import CELL_CENTERS, POSITION_TOLERANCE

FOLDER = Path("outputs/unseen/u240")


def measure(index, tick):
    path = FOLDER / f"{index:02}.npz"
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["trace_sha256"] == checksum(path)
    assert record["decisions"][1][0] == tick
    part = record["decisions"][0][2][0]
    (body,) = [c["body"] for c in record["cards"] if c["part"] == part]
    with np.load(path) as trace:
        position = trace["qpos"][tick, 6:].reshape(4, 7)[body, :3]
        assert np.array_equal(trace["site"][0], record["site"])
    nominal = (np.array(record["site"]) + CELL_CENTERS[part]) * 1000
    a = np.deg2rad(record["mount"]["yaw_deg"])
    c, s = np.cos(a), np.sin(a)
    fixture = record["mount"]["base_mm"] + np.array([[c, -s], [s, c]]) @ nominal
    err = np.linalg.norm(position[:2] * 1000 - [nominal, fixture], axis=1)
    print(
        index,
        "piece",
        part,
        "time",
        tick,
        "height mm",
        round(1000 * position[2], 2),
        "world, fixture mm",
        err.round(3).tolist(),
    )
    return err


def report():
    summary = json.loads(Path("experiments/unseen/u240/summary.json").read_text())
    errors = np.stack([measure(r["index"], r["at"]) for r in summary["checks"]])
    assert errors.shape == (8, 2)
    assert np.array_equal(errors[6:, 0], errors[6:, 1])
    shifted = errors[:6]
    print("perturbed median mm", np.median(shifted, axis=0).round(3).tolist())
    hits = (shifted <= 1000 * POSITION_TOLERANCE).sum(axis=0)
    print(
        "perturbed within 2 mm", hits.tolist(), "passed", bool(hits[1] >= 2 + hits[0])
    )


if __name__ == "__main__":
    report()
