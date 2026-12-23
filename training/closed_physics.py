"""Diagnostic replay for failed runs. Does not confer a pass on the strict audit."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import SETTLE_TICKS, apply_conditions, checksum
from floating_scene import score_at
from pixel_layout import layout
from sim import Sim
from verify_neural import repredict


def replay(folder, weights, output):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    assert report["complete"] and list(plan["weights"].values()) == [checksum(weights)]
    trace = repredict(folder, plan, weights, 341)
    s = Sim(render=False)
    problems = []
    wins = 0
    commands = 0
    try:
        for i, row in enumerate(report["trials"]):
            fruit = plan["fruits"][i]
            layout(s, int(plan["seed"]), i, fruit)
            apply_conditions(s, plan, i)
            previous = None
            for tick, event, goal in row["decisions"]:
                if event == "skip" and previous[0] == goal[0]:
                    problems.append(
                        {"index": i, "tick": tick, "detail": "skip reused cube"}
                    )
                previous = goal
            with np.load(folder / f"{i:02}.npz") as log:
                q, a, raw = log["qpos"], log["action"], log["raw"]
                assert len(a) == row["steps"] and len(q) == len(a) + SETTLE_TICKS + 1
                np.testing.assert_array_equal(
                    a,
                    np.clip(
                        raw[: len(a)].astype(float),
                        *s.model.actuator_ctrlrange[s._actuators].T,
                    ),
                )
                np.testing.assert_array_equal(q[0], s.data.qpos)
                for k in range(len(q) - 1):
                    if k < len(a):
                        s.step(a[k], render=False, telemetry=False)
                    else:
                        s.advance(telemetry=False)
                    np.testing.assert_array_equal(q[k + 1], s.data.qpos)
                measured = score_at(s, fruit, row["site"])
                measured["success"] = measured["success"] and row["stopped"]
                assert all(row[k] == v for k, v in measured.items())
                wins += int(measured["success"])
                commands += len(a)
                print("physics", i, measured["success"], flush=True)
    finally:
        s.close()
    assert wins == report["successes"]
    print("commands", commands, "wins", wins, "protocol violations", problems)
    output.write_text(
        json.dumps(
            dict(
                seed=plan["seed"],
                episodes=len(report["trials"]),
                successes=wins,
                commands=commands,
                violations=problems,
                **trace,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("folder", "weights", "output"):
        p.add_argument(n, type=Path)
    replay(**vars(p.parse_args()))
