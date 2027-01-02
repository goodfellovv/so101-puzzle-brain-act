"""U241. Frequency of near-complete squares in all previously verified full tasks."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from sim import CELL_CENTERS, POSITION_TOLERANCE, YAW_TOLERANCE
from task import face_yaw, upright, yaw_error

KEYS = (15, 22, 24, 45, 61, 81, 104, 106, 140, 142, 194)


def near(q, row):
    bodies = q[6:].reshape(4, 7)
    ordered = np.array([v["part"] for v in row["cards"]]).argsort()
    pos = bodies[ordered, :3]
    face = row["label"] % 6
    target = np.asarray(row["site"]) + CELL_CENTERS
    error = np.linalg.norm(pos[:, :2] - target, axis=1)
    if np.max(error) > 0.006 or (error > POSITION_TOLERANCE).sum() != 1:
        return None
    if np.max(np.abs(pos[:, 2] - 0.020)) > 0.001:
        return None
    cube = SimpleNamespace(xmat=np.empty(9))
    for rot in bodies[:, 3:]:
        mujoco.mju_quat2Mat(cube.xmat, rot)
        if (
            not upright(cube, face)
            or yaw_error(face_yaw(cube, face), 0) > YAW_TOLERANCE
        ):
            return None
    return int(error.argmax())


def run():
    totals = np.zeros(6, dtype=int)
    for k in KEYS:
        source = Path("experiments/unseen") / f"u{k}"
        report = json.loads((source / "results.json").read_text())
        verified = json.loads((source / "verified.json").read_text())
        assert verified["replayed"] == len(report["trials"]) == 10
        assert verified["successes"] == report["successes"]
        (folder,) = Path(f"outputs/unseen/u{k}").glob("acceptance-*")
        counts = np.zeros_like(totals)
        for i, row in enumerate(report["trials"]):
            assert row["count"] == 4 and row["index"] == i
            path = folder / f"{i:02}.npz"
            with path.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest() == row["trace_sha256"]
                )
            with np.load(path) as log:
                q = log["qpos"]
            found = aim = False
            for t, _, target in row["decisions"][1:]:
                if target is None:
                    continue
                part = near(q[t], row)
                if part is not None:
                    found = True
                    aim |= target[0] == part
            failed = not row["success"]
            counts += [
                1,
                failed,
                failed and found,
                failed and aim,
                failed and found and len(row["placed"]) < 3,
                found and not failed,
            ]
        print(k, counts, flush=True)
        totals += counts
    print(
        "trials, failed, near failed, requested, later damaged, recovered",
        totals,
        "passed",
        bool(10 * totals[2] >= totals[1]),
        flush=True,
    )


if __name__ == "__main__":
    run()
