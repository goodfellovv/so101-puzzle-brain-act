"""Audit where attempts lost progress, independently of the policy's outputs."""

import json
from pathlib import Path

import numpy as np

from training.unseen_damage import audit


def check(folder):
    results = json.loads((folder / "results.json").read_text())
    seen, moved, late, cache = set(), set(), 0, {}
    near = 0
    for row in audit(folder):
        part, i, start = row["part"], row["i"], row["step"]
        end = start + row["span"]
        trial = results["trials"][i]
        if i not in cache:
            order = np.argsort([c["part"] for c in trial["cards"]])
            with np.load(folder / f"{i:02}.npz") as r:
                cache[i] = r["qpos"][:, 6:].reshape(-1, 4, 7)[:, order, :3] * 1000
        xyz = cache[i][start : end + 1]
        cells = 1000 * np.array(trial["site"]) + 20.5 * np.array(
            [[-1, 1], [1, 1], [-1, -1], [1, -1]]
        )
        dist = np.linalg.norm(xyz[:, :, :2] - cells, axis=-1)
        if (i, part) in seen or row["distance"] <= 5:
            if row["distance"] <= 5:
                near += 1
                for other in np.where((dist[0] <= 5) & (dist.max(0) > 25))[0]:
                    moved.add((i, int(other)))
                    print(
                        "moved",
                        i,
                        part,
                        start,
                        int(other),
                        dist[0, other].round(2),
                        dist[:, other].max().round(1),
                    )
            seen.add((i, part))
            continue
        seen.add((i, part))
        z, e = xyz[:, part, 2], dist[:, part]
        if row["lift"] != part:
            j = min(len(z) - 1, 220)
            change = np.linalg.norm(xyz[j, part, :2] - xyz[0, part, :2])
            print(
                "miss" if not row["short"] else "short",
                i,
                part,
                start,
                j,
                z[: j + 1].max().round(1),
                change.round(1),
                row["lift"],
            )
        elif e[-1] > 2:
            above = np.where(z >= 30)[0]
            j = above[-1] + 1
            near_goal = e[max(0, j - 20) : j].min()
            late += int(j < len(z) and near_goal <= 5)
            contact = np.flatnonzero(z[j:] <= 20.2) + j
            shift = (
                None
                if not len(contact)
                else float(
                    np.linalg.norm(xyz[-1, part, :2] - xyz[contact[0], part, :2]).round(
                        2
                    )
                )
            )
            print(
                "off",
                i,
                part,
                start,
                j,
                len(z) - 1 - j,
                near_goal.round(2),
                shift,
                e[-1].round(2),
            )
    return np.array([late, near, len(moved)])


if __name__ == "__main__":
    total = np.zeros(3, dtype=int)
    for name in ["u45", "u61", "u81", "u104"]:
        (f,) = (Path("outputs/unseen") / name).glob("acceptance-*")
        print(name)
        total += check(f)
    print("late, near, moved", total)
