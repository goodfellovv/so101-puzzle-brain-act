"""Audit decision boundaries from recorded physical poses after a trial has finished."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim import CELL_CENTERS, CUBES, Sim
from task import face_yaw, top_face


def review(path):
    row = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as trace:
        q = trace["qpos"]
        scene = Sim(render=False)
        previous = 0
        try:
            print(
                row["command"],
                "available",
                row["available"],
                "predicted",
                row["predicted"],
                "success",
                row["success"],
            )
            for dh, decision, _ in row["decisions"][1:]:
                action = trace["goal"][dh - 1]
                scene.data.qpos[:] = q[dh]
                mujoco.mj_forward(scene.model, scene.data)
                pieces = []
                for card, name in zip(row["cards"], CUBES, strict=True):
                    c = card["part"]
                    addr = int(scene.model.joint(name + "_free").qposadr[0])
                    lift = 1000 * (q[previous:dh, addr + 2].max() - q[0, addr + 2])
                    if not card["wanted"] and lift < 1:
                        continue
                    body = scene.data.body(name)
                    dist = (
                        np.linalg.norm(body.xpos[:2] - row["site"] - CELL_CENTERS[c])
                        * 1000
                    )
                    f = top_face(body)
                    pieces.append(
                        [
                            card["identity"],
                            round(float(lift), 1),
                            f,
                            round(float(dist), 2),
                            round(float(np.rad2deg(face_yaw(body, f))), 2),
                        ]
                    )
                print(
                    previous,
                    dh,
                    decision,
                    "previous target",
                    action.tolist(),
                    "[identity,lift,face,mm,deg]",
                    pieces,
                )
                previous = dh
        finally:
            scene.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    for path in p.parse_args().paths:
        review(path)
