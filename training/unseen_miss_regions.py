"""U211. Compare initial local crowding and failed pickups without fitting on tests."""

import json
from pathlib import Path

import numpy as np

from training.unseen_damage import audit


def groups(number):
    (folder,) = Path("outputs/unseen", f"u{number}").glob("acceptance-*")
    trials = json.loads((folder / "results.json").read_text())["trials"]
    rows = list(audit(folder))
    for trial in trials:
        i = trial["index"]
        with np.load(folder / f"{i:02}.npz") as r:
            order = np.argsort([c["part"] for c in trial["cards"]])
            p = r["qpos"][:, 6:].reshape(-1, 4, 7)[:, order, :2] * 1000
        seen = set()
        for row in rows:
            if row["i"] != i or row["part"] in seen:
                continue
            start = row["step"]
            end = start + row["span"]
            who = row["part"]
            seen.add(who)
            if end == trial["steps"] and not trial["stopped"]:
                continue
            pos = p[start, who]
            radius = np.linalg.norm(pos)
            near = np.linalg.norm(p[start] - pos, axis=1)
            gap = np.delete(near, who).min()
            move = np.linalg.norm(
                p[start : min(end, start + 220) + 1, who] - pos, axis=1
            ).max()
            missed = row["lift"] is None
            if missed:
                print(
                    number,
                    i,
                    who,
                    row["span"],
                    "r, neighbor, move",
                    np.round([radius, gap, move], 2),
                )
            yield [radius >= 255, gap < 70, missed, move >= 0.5, row["short"]]


if __name__ == "__main__":
    data = np.array([r for k in (45, 61, 81, 104, 140, 106, 142) for r in groups(k)])
    edge, close, miss, shift, short = data.T
    assert len(data) == 271 and miss.sum() == 18
    either = edge | close
    for name, g in [
        ("edge", edge),
        ("close", close),
        ("either", either),
        ("rest", ~either),
    ]:
        print(name, g.sum(), miss[g].sum(), "ratio", miss[g].mean())
    print("miss shifted", shift[miss].sum(), "short", short[miss].sum())
    print(
        "passed",
        miss[either].sum() > 9 and miss[either].mean() > 2 * miss[~either].mean(),
    )
