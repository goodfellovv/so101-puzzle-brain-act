"""U213. Inspect hand orientation offline, without using observations for training."""

import json
from pathlib import Path

import mujoco
import numpy as np

from training.unseen_damage import audit
from training.unseen_miss_time import tracking


def match(env, q, cube, pos):
    env.data.qpos[:] = q
    mujoco.mj_forward(env.model, env.data)
    hand = env.data.site("gripperframe")
    axis = hand.xmat.reshape(3, 3)[:, 2].copy()
    rel = axis @ (np.array([*pos, 20]) - hand.xpos * 1000)
    axis[2] = 0
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, cube)
    alignment = np.abs(axis @ rot.reshape(3, 3)).max() / np.linalg.norm(axis)
    yaw = np.degrees(np.arccos(np.clip(alignment, -1, 1)))
    return rel, yaw


def timing(env, number):
    (folder,) = Path("outputs/unseen", f"u{number}").glob("acceptance-*")
    trials = json.loads((folder / "results.json").read_text())["trials"]
    rows = list(audit(folder))
    for trial in trials:
        i = trial["index"]
        with np.load(folder / f"{i:02}.npz") as r:
            order = np.argsort([c["part"] for c in trial["cards"]])
            q = r["qpos"]
            p = q[:, 6:].reshape(-1, 4, 7)[:, order, :2] * 1000
            commands = r["action"]
        seen = set()
        for row in rows:
            if row["i"] != i or row["part"] in seen:
                continue
            start = row["step"]
            end = start + row["span"]
            who = row["part"]
            seen.add(who)
            if end == trial["steps"] and not trial["stopped"]:
                continue
            pos = p[start, who]
            radius = np.linalg.norm(pos)
            joint = q[start + 92, :6]
            cube = q[start, 9 + order[who] * 7 : 13 + order[who] * 7]
            early = match(env, q[start + 89, :6], cube, pos)
            descent = match(env, joint, cube, pos)
            predicted = match(env, commands[start + 92], cube, pos)
            missed = row["lift"] is None
            if missed:
                print(
                    number,
                    i,
                    who,
                    round(radius),
                    "early, at 92, command",
                    np.round([*early, *descent, *predicted], 2),
                )
            yield [radius >= 255, missed, *early, *descent, *predicted]


if __name__ == "__main__":
    env = tracking()
    data = np.array(
        [r for k in (45, 61, 81, 104, 140, 106, 142) for r in timing(env, k)]
    )
    edge, miss = data[:, :2].T.astype(bool)
    assert len(data) == 271 and (edge & miss).sum() == 11
    for name, g in [
        ("far misses", edge & miss),
        ("far lifted", edge & ~miss),
        ("remaining misses", ~edge & miss),
        ("remaining lifted", ~edge & ~miss),
    ]:
        print(
            name,
            g.sum(),
            "negative",
            (data[g, 4] < 0).sum(),
            "q50",
            np.round(np.median(data[g, 2:], axis=0), 2),
        )
    lateral, theta = np.median(data[edge & miss, 4:6], axis=0) - np.median(
        data[edge & ~miss, 4:6], axis=0
    )
    print("differences", lateral, theta, "passed", lateral <= -0.7 or theta >= 3)
