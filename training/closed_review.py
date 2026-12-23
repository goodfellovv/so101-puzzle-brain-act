"""Review a saved development trial. No policy model or actuator access."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from floating_scene import score_at
from sim import CUBES, Sim
from task import COMMANDS


def review(path):
    row = json.loads(path.read_text())
    fruit = next(k for k, v in COMMANDS.items() if v == row["command"])
    with np.load(path.with_suffix(".npz")) as trace:
        positions = trace["qpos"]
        labels = trace["goal"]
    env = Sim(render=False)
    try:
        prev = 0
        for tick, choice, _ in row["decisions"][1:]:
            cube, face, _, slot = labels[tick - 1]
            env.data.qpos[:] = positions[tick]
            mujoco.mj_forward(env.model, env.data)
            evaluation = score_at(env, fruit, row["site"])["cells"]
            cell = evaluation[slot]
            heights = []
            for name in CUBES:
                address = int(env.model.joint(name + "_free").qposadr[0])
                heights.append(
                    round(float(positions[prev:tick, address + 2].max() * 1000), 2)
                )
            print(
                path.stem,
                tick,
                choice,
                "for previous cube",
                int(cube),
                "maximum heights mm",
                heights,
                "face wanted/found",
                int(face),
                cell["face_up"],
                "mm/deg",
                round(cell["center_error_mm"], 3),
                round(cell["yaw_error_deg"], 3),
                "accepted cells",
                [i for i, x in enumerate(evaluation) if x["success"]],
            )
            prev = tick
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    for path in p.parse_args().paths:
        review(path)
