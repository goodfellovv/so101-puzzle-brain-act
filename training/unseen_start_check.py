"""Offline U110 physical replay with two-jaw contact checks. No policy calls."""

import json

import numpy as np

from brain_act.neural import EVENTS
from expert.kinematics import has_grasp
from sim import CUBES
from training.closed_mount import RandomMount
from training.trio_sources import TrainingSim
from training.unseen_start import OUT, PRINT, configure


def replay(env, rig, row):
    i, shifted = row["index"], row["shifted"]
    setup = configure(env, rig, i, shifted)
    for k, v in setup.items():
        assert row[k] == v
    with np.load(OUT / f"{i}-{int(shifted)}.npz") as f:
        assert json.loads(str(f["row"])) == row
        obs = f["obs"]
    held = longest = 0
    peak = 0.0
    for values in obs:
        np.testing.assert_array_equal(env.data.qpos[:6].astype(np.float32), values[:6])
        if EVENTS[int(values[18])] != "stop":
            env.step(values[12:18], render=False, telemetry=False)
        z = np.array([env.data.body(k).xpos[2] for k in CUBES])
        np.testing.assert_array_equal(z, values[19:])
        cube = env.data.body(CUBES[row["part"]])
        contact = has_grasp(env, cube) and cube.xpos[2] > 0.055
        if contact:
            peak = max(peak, float(cube.xpos[2]))
        held = held + 1 if contact else 0
        longest = max(held, longest)
    return {
        "index": i,
        "shifted": shifted,
        "continuous": longest,
        "end": held > 0,
        "peak_held_mm": 1000 * peak,
    }


def run():
    data = json.loads((OUT / "summary.json").read_text())
    assert len(data["trials"]) == 12
    checks = []
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        for row in data["trials"]:
            result = replay(env, rig, row)
            print(result, flush=True)
            checks.append(result)
    finally:
        env.close()
    passed = all(
        r["continuous"] >= 3 or not row["lifted"]
        for r, row in zip(checks, data["trials"], strict=True)
    )
    (OUT / "contacts.json").write_text(
        json.dumps({"passed": passed, "checks": checks}, indent=2) + "\n"
    )
    print(
        "at least three",
        sum(c["continuous"] >= 3 for c in checks),
        "at end",
        sum(c["end"] for c in checks),
        "passed",
        passed,
        flush=True,
    )


if __name__ == "__main__":
    run()
