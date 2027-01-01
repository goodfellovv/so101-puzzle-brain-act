"""Post-hoc measurement on already published, immutable test traces. No fitting."""

import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from sim import FACE_NORMALS, FACE_RIGHT, MIN_NORMAL_Z, YAW_TOLERANCE
from training.unseen_damage import audit


def aligned(orientation, face):
    axes = np.zeros(9)
    mujoco.mju_quat2Mat(axes, orientation)
    axes = axes.reshape(3, 3)
    right = axes @ FACE_RIGHT[face]
    return (
        axes[2] @ FACE_NORMALS[face] >= MIN_NORMAL_Z
        and abs(np.arctan2(right[1], right[0])) <= YAW_TOLERANCE
    )


def counts(number):
    (folder,) = Path("outputs/unseen", f"u{number}").glob("acceptance-*")
    trials = json.loads((folder / "results.json").read_text())["trials"]
    rows = list(audit(folder))
    stats = Counter()
    for trial in trials:
        i = trial["index"]
        with np.load(folder / f"{i:02}.npz") as r:
            order = np.argsort([c["part"] for c in trial["cards"]])
            p = r["qpos"][:, 6:].reshape(-1, 4, 7)[:, order]
        stats["inventory"] += (
            trial["predicted"] != trial["available"] or trial["number"] != 4
        )
        seen = set()
        moved = False
        for row in rows:
            if row["i"] != i:
                continue
            end = row["step"] + row["span"]
            who = row["part"]
            moved |= bool(row["other"])
            if who in seen:
                continue
            seen.add(who)
            if end == trial["steps"] and not trial["stopped"]:
                stats["cut"] += 1
                continue
            stats["tried"] += 1
            if row["wrong"]:
                kind = "other"
            elif row["lift"] is None:
                kind = "no_lift"
            elif row["residual"] > 10:
                kind = "far"
            elif not aligned(p[end, who, 3:], trial["label"] % 6):
                kind = "pose"
            elif row["residual"] > 2:
                kind = "near"
            else:
                kind = "aligned"
            stats[kind] += 1
        stats["displaced"] += moved
        stats["untried"] += 4 - len(seen)
        stats["failed"] += not trial["success"]
        stats["failed_and_moved"] += moved and not trial["success"]
    assert stats["tried"] + stats["cut"] + stats["untried"] == 40
    print(number, dict(stats), flush=True)
    return stats


def share(stats):
    return (stats["other"] + stats["pose"]) / stats["tried"]


if __name__ == "__main__":
    prior = sum((counts(k) for k in (45, 61, 81)), Counter())
    matched = sum((counts(k) for k in (104, 140)), Counter())
    known = sum((counts(k) for k in (106, 142)), Counter())
    for name, stats in [
        ("unseen", prior + matched),
        ("matched", matched),
        ("fruits", known),
    ]:
        print(name, dict(stats), "share", share(stats))
    print(
        "difference",
        share(prior + matched) - share(known),
        share(matched) - share(known),
    )
    print("passed", share(prior + matched) - share(known) >= 0.03)
