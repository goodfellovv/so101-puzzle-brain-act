"""U315. Group consecutive attempts in completed logs. Offline diagnosis only."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from sim import CELL_CENTERS

SUITES = (15, 22, 24, 45, 61, 81, 104, 106, 140, 142, 194, 196, 223, 225)


def attempts(episode, xyz):
    decisions = episode["decisions"] + [[episode["steps"], "end", None]]
    for (a, _, target), (b, _, _) in itertools.pairwise(decisions):
        if target is None:
            continue
        piece = target[0]
        dest = np.asarray(episode["site"]) + CELL_CENTERS[piece]
        views = xyz[a : min(b, a + 220) + 1]
        peak = views[:, :, 2].max(0)
        far = np.linalg.norm(dest - views[0, piece, :2]) > 0.012
        lifted = peak[piece] > 0.045
        truncated = b == episode["steps"] and b - a < 220 and not episode["stopped"]
        other = np.any(np.delete(peak, piece) > 0.045)
        shift = np.linalg.norm(xyz[b, piece, :2] - xyz[a, piece, :2]) * 1000
        yield {
            "piece": piece,
            "tick": a,
            "miss": bool(far and not lifted and not truncated),
            "held_other": bool(other),
            "lifted": bool(lifted),
            "move": round(float(shift), 2),
        }


def audit(folder):
    results = json.loads((folder / "results.json").read_text())["trials"]
    assert len(results) == 10
    for i, episode in enumerate(results):
        path = folder / f"{i:02}.npz"
        with path.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest() == episode["trace_sha256"]
            )
        assert episode["index"] == i and episode["count"] == 4
        ids = np.argsort([c["part"] for c in episode["cards"]])
        assert [episode["cards"][j]["part"] for j in ids] == list(range(4))
        with np.load(path) as trace:
            xyz = trace["qpos"][:, 6:].reshape(-1, 4, 7)[:, ids, :3]
        rows = list(attempts(episode, xyz))
        runs = []
        for p, group in itertools.groupby(
            rows, lambda r: r["piece"] if r["miss"] else None
        ):
            block = list(group)
            if p is None or len(block) < 2:
                continue
            t = block[-1]["tick"]
            again = any(x["tick"] > t and x["piece"] == p and x["lifted"] for x in rows)
            runs.append(
                {
                    "part": p,
                    "time": block[0]["tick"],
                    "moves": [x["move"] for x in block],
                    "other": sum(x["held_other"] for x in block),
                    "eventual_lift": again,
                }
            )
        yield i, episode["success"], runs


def run():
    losses, recovered, failures = set(), set(), set()
    other = n = 0
    for suite in SUITES:
        (folder,) = Path(f"outputs/unseen/u{suite}").glob("acceptance-*")
        for i, ok, repeats in audit(folder):
            n += 1
            if not ok:
                failures.add((suite, i))
            if not repeats:
                continue
            print(suite, i, ok, json.dumps(repeats), flush=True)
            if ok:
                continue
            losses.add((suite, i))
            if all(x["eventual_lift"] for x in repeats):
                recovered.add((suite, i))
            if any(x["other"] for x in repeats):
                other += 1
    assert n == 140 and len(failures) == 48
    varied = len({suite for suite, _ in losses})
    print(
        "trials, failed, repeated in failed, suites, other lifted, later lifted",
        n,
        len(failures),
        len(losses),
        varied,
        other,
        len(recovered),
    )
    print("passed", len(losses) >= 6 and varied >= 3)


if __name__ == "__main__":
    run()
