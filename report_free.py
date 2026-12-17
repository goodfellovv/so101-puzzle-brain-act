"""Summarize actual coverage and repeated actions in an existing continuous-layout run."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim import CUBES, FACE_NORMALS, JOINTS


def repeated_tail(actions, max_window=48):
    """Report exact terminal periodicity, without guessing the reason for repetition."""
    for size in range(1, min(max_window, len(actions) // 3) + 1):
        changed = np.flatnonzero(np.any(actions[size:] != actions[:-size], axis=1))
        start = int(changed[-1] + 1) if len(changed) else 0
        count = (len(actions) - start) // size
        if count >= 3:
            return {"start": start, "period": size, "complete_blocks": count}
    return None


def summarize(folder):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    if (
        plan.get("distribution") not in {"free-v1", "tabletop-v1"}
        or not report["complete"]
    ):
        raise ValueError("Expected a complete continuous-layout evaluation")
    q = []
    tails = {}
    for trial in report["trials"]:
        name = f"{trial['index']:02d}"
        with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
            # The scene stores the six arm joints before the four cube free joints.
            q.append(data["qpos"][0, len(JOINTS) :].reshape(len(CUBES), 7))
            repeated = repeated_tail(data["action"])
            if repeated:
                tails[name] = repeated
    q = np.stack(q)
    xy = q[:, :, :2]
    r = np.linalg.norm(xy - [0.0388353, 0], axis=2) * 1000
    d = np.linalg.norm(xy[:, :, None] - xy[:, None, :], axis=3) * 1000
    # World vertical in local cube coordinates, from the initial quaternion.
    w, x, y, z = q[:, :, 3:].transpose(2, 0, 1)
    up = np.stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=2
    )
    face = (up @ FACE_NORMALS.T).argmax(2)
    return {
        "distinct_centers": len(np.unique(xy.reshape(-1, 2), axis=0)),
        "radius_mm": [float(r.min()), float(r.max())],
        "min_separation_mm": float(d[:, ~np.eye(len(CUBES), dtype=bool)].min()),
        "initial_faces": np.bincount(face.flatten(), minlength=6).tolist(),
        "initial_faces_per_cube": [
            np.bincount(col, minlength=6).tolist() for col in face.T
        ],
        "periodic_tails": tails,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2))
