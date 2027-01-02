"""Offline U354. No policy import, optimizer, simulation or live observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STUDIES = (
    15,
    22,
    24,
    45,
    61,
    81,
    104,
    106,
    140,
    142,
    194,
    196,
    223,
    225,
    285,
    287,
    329,
    339,
)
DOCS = Path("experiments/unseen")
GROUPS = {"unseen-full-v1", "reference-fruits-v1", "unseen-stickers-v1"}


def load(p):
    return json.loads(p.read_text())


def measured(rows):
    n = len(rows)
    misses = sum(not t["complete"] for t in rows)
    return {
        "trials": n,
        "successes": n - misses,
        "failures": misses,
        "failure_rate": misses / n if n else None,
        "correct_inventory": sum(t["inventory"] for t in rows),
        "stopped": sum(t["stopped"] for t in rows),
        "placed": sum(t["placed"] for t in rows),
    }


def group(rows):
    near = measured([t for t in rows if t["min_mm"] < 40])
    other = measured([t for t in rows if t["min_mm"] >= 40])
    return {"under_40": near, "at_least_40": other}


def evaluate(parent):
    records = []
    sets = {}
    corners = np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]]) * 0.0205
    for study in STUDIES:
        label = f"u{study}"
        truth = load(DOCS / label / "verified.json")
        assert truth["distribution"] in GROUPS
        trials = load(DOCS / label / "results.json")["trials"]
        assert len(trials) == truth["replayed"] == 10
        assert sum(t["success"] for t in trials) == truth["successes"]
        (location,) = (parent / label).glob("acceptance-*")
        for i, t in enumerate(trials):
            assert (
                t["count"] == 4
                and str(t["seed"]) == str(truth["seed"])
                and i == t["index"]
            )
            path = location / f"{i:02}.npz"
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == t["trace_sha256"]
            with np.load(path, allow_pickle=False) as data:
                assert np.array_equal(data["site"][0], t["site"])
                xy = data["qpos"][0, 6:].reshape(4, 7)[:, :2]
            centers = np.asarray(t["site"]) + corners
            dist = np.linalg.norm(xy[:, None, :] - centers[None, :, :], axis=2)
            records.append(
                {
                    "study": label,
                    "index": i,
                    "min_mm": float(dist.min() * 1000),
                    "complete": t["success"],
                    "inventory": t["predicted"] == t["available"] and t["number"] == 4,
                    "stopped": t["stopped"],
                    "placed": len(t["placed"]),
                }
            )
        sets[label] = group(records[-10:])
    assert len(records) == 180
    total = group(records)
    left, right = total.values()
    total["supported"] = (
        min(left["trials"], right["trials"]) >= 10
        and left["failure_rate"] - right["failure_rate"] >= 0.20
    )
    print(total)
    return {"summary": total, "groups": sets, "trials": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "traces", type=Path, help="Local directory with full u15 through u339 archives"
    )
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = evaluate(args.traces)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
