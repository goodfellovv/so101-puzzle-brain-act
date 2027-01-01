"""When and where did unrequested pieces first move? Read published records only."""

import hashlib
import json
from pathlib import Path

import numpy as np


def first(key):
    path = Path("outputs/unseen", key)
    if key != "u153":
        (path,) = path.glob("acceptance-*")
    trials = json.loads((path / "results.json").read_text())["trials"]
    assert len(trials) == (12 if key == "u153" else 10)
    for i, trial in enumerate(trials):
        trace = path / f"{i:02}.npz"
        with trace.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == trial["trace_sha256"]
        if trial["others_untouched"]:
            continue
        with np.load(trace) as r:
            latent = r["latent"]
            xyz = r["qpos"][:, 6:].reshape(-1, 4, 7)[:, :, :3] * 1000
        for other in trial["cards"]:
            if other["wanted"] or (other["lift_mm"] < 5 and other["shift_mm"] <= 2):
                continue
            j = other["body"]
            t = int(
                np.flatnonzero(np.linalg.norm(xyz[:, j] - xyz[0, j], axis=-1) > 0.5)[0]
            )
            start, _, goal = [
                d for d in trial["decisions"] if d[0] < t and d[2] is not None
            ][-1]
            k = [
                c["body"]
                for c in trial["cards"]
                if c["wanted"] and c["part"] == goal[0]
            ]
            distance = height = None
            hit = False
            if k:
                k = k[0]
                distance = np.linalg.norm(xyz[start, k, :2] - xyz[start, j, :2])
                height = xyz[start : t + 1, k, 2].max()
                hit = t - start <= 220 and distance <= 75
            print(
                key,
                i,
                j,
                "shift",
                round(other["shift_mm"], 2),
                "tick",
                t,
                "elapsed",
                t - start,
                "latent",
                int(latent[min(t - 1, len(latent) - 1), 0]),
                "distance, lift height",
                (round(distance, 1), round(height, 1))
                if distance is not None
                else "absent",
                "initial xy",
                xyz[0, j, :2].round(1),
                flush=True,
            )
            yield bool(hit)


if __name__ == "__main__":
    results = [x for key in ["u105", "u141", "u153", "u195"] for x in first(key)]
    print(
        "near and early",
        sum(results),
        "of",
        len(results),
        "passed",
        sum(results) > len(results) / 2,
    )
