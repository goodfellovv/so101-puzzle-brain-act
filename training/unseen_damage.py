"""Audit signed evaluation traces offline. Never imported by a controller."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def audit(folder):
    results = json.loads((folder / "results.json").read_text())
    assert len(results["trials"]) == 10
    for i, d in enumerate(results["trials"]):
        path = folder / f"{i:02}.npz"
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == d["trace_sha256"]
        assert d["index"] == i and d["count"] == 4
        ids = np.argsort([c["part"] for c in d["cards"]])
        assert [d["cards"][j]["part"] for j in ids] == list(range(4))
        with np.load(path) as trace:
            xyz = trace["qpos"][:, 6:].reshape(-1, 4, 7)[:, ids, :3]
        site = np.array(d["site"])
        cells = site + 0.0205 * np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])
        error = np.linalg.norm(xyz[:, :, :2] - cells, axis=-1) * 1000
        decisions = d["decisions"] + [[d["steps"], "end", None]]
        for (start, event, goal), (end, _, _) in itertools.pairwise(decisions):
            if goal is None:
                continue
            piece = goal[0]
            stop = min(end, start + 220)
            window = xyz[start : stop + 1, :, 2]
            index = np.argwhere(window > 0.045)
            lift = int(index[0, 1]) if len(index) else None
            before = error[start] <= 2.0
            moved = error[start : end + 1].max(0) > 5.0
            affected = np.flatnonzero(before & moved).tolist()
            yield {
                "i": i,
                "pass": d["success"],
                "inventory": d["available"] == d["predicted"],
                "step": start,
                "event": event,
                "span": end - start,
                "part": piece,
                "distance": round(float(error[start, piece]), 2),
                "lift": lift,
                "wrong": lift is not None and lift != piece,
                "miss": lift is None and end - start >= 220,
                "short": end - start < 220,
                "realign": bool(before[piece]),
                "displaced": affected,
                "other": [n for n in affected if n != piece],
                "residual": round(float(error[end, piece]), 2),
            }


def run(paths):
    for folder in paths:
        print(folder.name)
        rows = list(audit(folder))
        for key in ("wrong", "miss", "short", "realign", "displaced", "other"):
            selected = [r for r in rows if r[key]]
            episodes = {r["i"] for r in selected}
            failed = {r["i"] for r in selected if not r["pass"]}
            print(key, len(selected), "/", len(rows), sorted(episodes), sorted(failed))
        print(
            "inventory mismatch", sorted({r["i"] for r in rows if not r["inventory"]})
        )
        for r in rows:
            if not r["pass"] and (
                r["wrong"] or r["miss"] or r["displaced"] or r["residual"] > 2.0
            ):
                print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    run(p.parse_args().folders)
