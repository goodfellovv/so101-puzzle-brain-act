"""Find post-release disturbances from qpos logs, without feeding them to the actor."""

from pathlib import Path

import numpy as np

from task import CELL_CENTERS


def analyze(folder):
    for f in sorted(Path(folder).glob("*.npz")):
        with np.load(f) as z:
            boxes = z["qpos"][:, 6:].reshape(-1, 4, 7)[:, :, :3]
        d = (boxes[:, :, :2] - [0.24, 0] - np.asarray(CELL_CENTERS)) * 1000
        for j in range(4):
            times = np.flatnonzero(
                (np.linalg.norm(d[:, j], axis=1) < 20) & (boxes[:, j, 2] < 0.023)
            )
            if not len(times):
                print(f.name, j, "not placed")
                continue
            k = min(len(d) - 1, times[0] + 22)
            drift = np.linalg.norm(d[-1, j] - d[k, j])
            if drift > 0.45:
                print(
                    f.name,
                    j,
                    "drift",
                    round(drift, 2),
                    "at",
                    k + np.argmax(np.linalg.norm(np.diff(d[k:, j], axis=0), axis=1)),
                )
            if np.linalg.norm(d[-1, j]) > 2:
                print(f.name, j, "failed", d[k, j].round(1), d[-1, j].round(1))


if __name__ == "__main__":
    import sys

    analyze(sys.argv[1])
