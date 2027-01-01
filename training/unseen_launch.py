"""Offline U172. Count fast vertical launches in already committed trials."""

import json
from pathlib import Path

import numpy as np


def episodes(key, which):
    (folder,) = Path("outputs/unseen", key).glob("acceptance-*")
    for i in which:
        record = json.loads((folder / f"{i:02}.json").read_text())
        with np.load(folder / f"{i:02}.npz") as data:
            pos = data["qpos"][:, 6:].reshape(-1, 4, 7)
            settle = int(data["settle"].item())
        assert len(pos) == record["steps"] + 1 + settle
        for j in range(4):
            z = pos[:, j, 2]
            height = float(z.max())
            if height <= 0.18:
                continue
            start = int(np.argmax(z > 0.18))
            window = max(0, start - 15)
            speeds = np.diff(z[window : start + 1]) * 30
            vmax = speeds.max()
            t = window + np.argmax(speeds)
            step, _, _ = max(
                (d for d in record["decisions"] if d[0] <= t), key=lambda d: d[0]
            )
            flying = vmax > 0.85
            print(
                key,
                i,
                "body",
                j,
                "height",
                round(height, 3),
                "rise",
                round(float(vmax), 3),
                "tick",
                t,
                "since request",
                t - step,
                "complete",
                record["success"],
                "launch",
                bool(flying),
            )
            if flying:
                yield i, int(t - step)


def run():
    n = 0
    for series in ("u45", "u61", "u81", "u104", "u106"):
        events = list(episodes(series, range(10)))
        print(
            series,
            "scenes",
            len({i for i, t in events}),
            "early",
            sum(t < 220 for i, t in events),
            "all",
            len(events),
        )
        n += len(events)
    print("history", n, "example", list(episodes("u140", [2])))
    print("inspect learning data", n >= 1)


if __name__ == "__main__":
    run()
