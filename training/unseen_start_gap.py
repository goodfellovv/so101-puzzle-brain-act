"""Measure initial occupancy offline from recorded acceptance states."""

import hashlib
import json
from pathlib import Path

import numpy as np


def audit(name):
    (folder,) = Path("outputs/unseen", name).glob("acceptance-*")
    rows = json.loads((folder / "results.json").read_text())["trials"]
    assert len(rows) == 10
    for i, row in enumerate(rows):
        f = folder / f"{i:02}.npz"
        with f.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest() == row["trace_sha256"]
            )
        first = row["decisions"][0][2]
        if first is None or not row["available"]:
            print(name, i, "skipped", row["available"], row["success"])
            continue
        with np.load(f) as trace:
            start = trace["qpos"][0, 6:].reshape(4, 7)[:, :2]
        offsets = 0.0205 * np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])
        target = np.array(row["site"]) + offsets[row["available"]]
        objects = [
            c["body"] for c in row["cards"] if not c["wanted"] or c["part"] != first[0]
        ]
        gap = np.abs(start[objects, None, :] - target[None, :, :]).max(-1).min() * 1000
        correct = row["available"] == row["predicted"]
        print(
            name,
            i,
            "gap",
            round(gap, 2),
            "inventory",
            correct,
            "success",
            row["success"],
        )
        yield (gap, correct, row["success"])


if __name__ == "__main__":
    data = np.array(
        [r for key in ["u45", "u46", "u61", "u62", "u81", "u82"] for r in audit(key)]
    )
    gap, composition, ok = data.T
    for threshold in (65, 50):
        near = gap < threshold
        for group in (near, ~near):
            print(
                threshold,
                "n",
                int(group.sum()),
                "mismatch",
                int((composition[group] == 0).sum()),
                "failed",
                int((ok[group] == 0).sum()),
                "rate",
                float(1 - ok[group].mean()) if group.any() else None,
            )
    print(
        "actionable",
        bool(near.sum() >= 3 and ok[~near].mean() - ok[near].mean() >= 0.2),
    )
