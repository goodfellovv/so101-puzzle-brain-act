"""Identify conditions associated with first-lift misses on past series, offline."""

import json
from pathlib import Path

import numpy as np

from training.unseen_damage import audit


def classify(folder):
    results = json.loads((folder / "results.json").read_text())
    seen = set()
    cache = {}
    for trial in audit(folder):
        i, part, step = trial["i"], trial["part"], trial["step"]
        if (i, part) in seen:
            continue
        seen.add((i, part))
        if trial["distance"] <= 5:
            continue
        if i not in cache:
            order = np.argsort([c["part"] for c in results["trials"][i]["cards"]])
            with np.load(folder / f"{i:02}.npz") as r:
                cache[i] = r["qpos"][:, 6:].reshape(-1, 4, 7)[:, order, :2]
        positions = cache[i][step]
        p = positions[part]
        nearest = np.linalg.norm(np.delete(positions, part, 0) - p, axis=-1).min()
        early = trial["short"] and trial["lift"] is None
        lifted = trial["lift"] == part
        yield {
            "id": (folder.parent.name, i, part),
            "close": bool(nearest < 0.075),
            "edge": bool(p[0] < 0.067),
            "far": bool(np.linalg.norm(p - [0.0388353, 0]) > 0.250),
            "miss": trial["wrong"] or trial["miss"],
            "short": early,
            "lifted": lifted,
            "off": lifted and trial["residual"] > 2.0,
            "neighbor": lifted and bool(trial["other"]),
        }


def measure(rows):
    counts = [
        sum(row[key] for row in rows)
        for key in ["miss", "short", "lifted", "off", "neighbor"]
    ]
    miss, short, lifted, _, _ = counts
    denom = len(rows) - short
    assert denom == miss + lifted
    return (len(rows), *counts, miss / denom if denom else 0)


def run():
    rows = []
    for name in ["u45", "u61", "u81", "u104"]:
        (folder,) = (Path("outputs/unseen") / name).glob("acceptance-*")
        rows.extend(classify(folder))
    print("trials, miss, short, lifted, off, neighbor, miss rate after excluding short")
    print("all", measure(rows))
    for k in ["close", "edge", "far"]:
        yes, no = [measure([d for d in rows if d[k] == flag]) for flag in (True, False)]
        print(k, yes, no, "condition", yes[1] >= 3 and yes[-1] >= 2 * no[-1])
    for row in rows:
        if row["miss"] or row["short"]:
            print(row["id"], [k for k in row if k != "id" and row[k]])


if __name__ == "__main__":
    run()
