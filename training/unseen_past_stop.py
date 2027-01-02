"""U303. Was the square already assembled when the next target was issued?"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sim import CELL_CENTERS, CUBES, POSITION_TOLERANCE, YAW_TOLERANCE, Sim
from task import face_yaw, on_table, top_face, upright, yaw_error
from training.unseen_almost_done import KEYS


def inspect(s, row, q):
    s.data.qpos[:] = q
    mujoco.mj_forward(s.model, s.data)
    site = np.array(row["site"])
    face = row["label"] % 6
    errors, angles, sides = [], [], []
    complete = True
    for card in sorted(row["cards"], key=lambda c: c["part"]):
        cube = s.data.body(CUBES[card["body"]])
        d = np.linalg.norm(cube.xpos[:2] - site - CELL_CENTERS[card["part"]])
        theta = yaw_error(face_yaw(cube, face), 0)
        complete &= (
            d <= POSITION_TOLERANCE
            and theta <= YAW_TOLERANCE
            and upright(cube, face)
            and on_table(s, cube)
        )
        errors.append(round(float(1000 * d), 3))
        angles.append(round(float(np.rad2deg(theta)), 3))
        sides.append(top_face(cube))
    tip = s.data.site("gripperframe").xpos
    roots = s.model.body_rootid
    boxes = {s.model.body(k).id for k in CUBES}
    base = s.model.body("base").id
    withdrawn = (
        tip[2] >= 0.09
        and np.linalg.norm(tip[:2] - site) >= 0.10
        and not any(
            (a == base and b in boxes) or (b == base and a in boxes)
            for a, b in (roots[s.model.geom_bodyid[c.geom]] for c in s.data.contact)
        )
    )
    return bool(complete and withdrawn), (errors, angles, sides, bool(withdrawn))


def audit(s, k, i, path, row):
    assert row["index"] == i and row["count"] == 4
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == row["trace_sha256"]
    found = weak = False
    with np.load(path) as trace:
        q, latent = trace["qpos"], trace["latent"]
        for t, _, target in row["decisions"][1:]:
            if target is None:
                continue
            good, data = inspect(s, row, q[t])
            if good or (k, i, t) in [(225, 4, 4396), (223, 6, 4058)]:
                confidence = latent[t, 1:]
                print(
                    k,
                    i,
                    t,
                    row["command"],
                    "geometry",
                    good,
                    *data,
                    "requested",
                    target[0],
                    "predicted",
                    confidence.round(4).tolist(),
                    "eventual",
                    row["success"],
                    flush=True,
                )
                found |= good
                weak |= good and confidence.min() < 0.5
    return np.array(
        [
            1,
            not row["success"],
            found,
            found and not row["success"],
            weak and not row["success"],
        ],
        int,
    )


def run(early):
    sim = Sim(render=False, light_render=True)
    totals = np.zeros(5, int)
    try:
        for k in (223, 225) if early else (*KEYS, 196, 223, 225):
            (folder,) = Path(f"outputs/unseen/u{k}").glob("acceptance-*")
            if early:
                indices = [6 if k == 223 else 4]
            else:
                report = json.loads((folder / "results.json").read_text())
                assert len(report["trials"]) == 10 and report["complete"]
                indices = range(10)
            for i in indices:
                path = folder / f"{i:02}.npz"
                row = json.loads(path.with_suffix(".json").read_text())
                if not early:
                    assert report["trials"][i] == row
                totals += audit(sim, k, i, path, row)
    finally:
        sim.close()
    print(
        "trials, failed, ready, lost, lost with weak visual response",
        totals.tolist(),
        flush=True,
    )
    if not early:
        print("passed", bool(totals[3] >= 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--early", action="store_true")
    run(p.parse_args().early)
