"""Offline U17 replay for identity and contact diagnosis. No policy in this script."""

import argparse
from pathlib import Path

import numpy as np

from floating_scene import remove_tape
from pixel_layout import layout
from sim import CELL_CENTERS, CUBES, Sim
from task import GOALS, top_face


def replay(path):
    log = np.load(path, allow_pickle=False)
    s = Sim(render=False, light_render=True)
    try:
        remove_tape(s)
        layout(s, 318583, 0, "клубника")
        print("strawberry target", GOALS["клубника"])
        goal = log[0, 12:32]
        xy = goal[-2:] + CELL_CENTERS[goal[14:18].argmax()]
        print("requested cube", goal[:4].argmax(), "target mm", np.round(xy * 1000, 3))
        print("cube id, positions mm, face and distance to target mm")
        for t, row in enumerate(log):
            np.testing.assert_array_equal(
                s.data.qpos[s._joint_qpos].astype("f"), row[:6]
            )
            if (
                t == 0
                or t == len(log) - 1
                or (t and not np.array_equal(log[t - 1, 32:44], row[32:44]))
            ):
                print("tick", t)
                for i, name in enumerate(CUBES):
                    b = s.data.body(name)
                    dist = np.linalg.norm(b.xpos[:2] - xy)
                    print(
                        i, (b.xpos * 1000).round(2), top_face(b), round(dist * 1000, 3)
                    )
            if t < len(log) - 1:
                s.step(
                    row[6:12].astype(float).clip(*s.model.actuator_ctrlrange.T),
                    render=False,
                    telemetry=False,
                )
        print("verified measurements", len(log))
    finally:
        s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "path", nargs="?", type=Path, default=Path("outputs/autonomous/u17.npy")
    )
    replay(**vars(p.parse_args()))
