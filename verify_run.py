"""Audit a saved evaluate.py series by replaying actions in an unmodified scene."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from evaluate import ACCEPTANCE_TICKS, SETTLE_TICKS, checksum, final_score, run_trial
from sim import SCENE_PATH, Sim
from task import COMMANDS, layout


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder, checkpoint, repredict_first=False):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    seed = int(plan["seed"])
    fruits = plan["fruits"]
    require(
        plan["scene"] == checksum(SCENE_PATH) and not plan["light_render"],
        "scene differs",
    )
    if plan["factory"] == "brain_act.hierarchy:load":
        from brain_act.hierarchy import load
    elif plan["factory"] == "brain_act.vla:load":
        from brain_act.vla import load
    elif plan["factory"] == "brain_act.policy:load":
        from brain_act.policy import load
    else:
        raise ValueError("unapproved factory")
    require(
        plan["weights"] == {checkpoint.name: checksum(checkpoint)}, "weight mismatch"
    )
    require(plan["ticks"] == ACCEPTANCE_TICKS and report["complete"], "incomplete")
    require(
        (1 << 127) <= seed < 1 << 128 if plan["acceptance"] else seed == 2**62 + 541,
        "wrong seed range",
    )
    require(
        len(fruits) == len(report["trials"]) == 10 and set(fruits) == set(COMMANDS),
        "invalid fruit coverage",
    )
    wins = 0
    sim = Sim(render=repredict_first)
    try:
        for i, (fruit, row) in enumerate(zip(fruits, report["trials"], strict=True)):
            key = layout(sim, seed, i, fruit)
            path = folder / f"{i:02d}.npz"
            with np.load(path, allow_pickle=False) as log:
                qpos = log["qpos"]
                actions = log["action"]
                require(row["key"] == key and row["index"] == i, "inconsistent layout")
                require(
                    row["command"] == str(log["command"]) == COMMANDS[fruit],
                    "command mismatch",
                )
                require(row["steps"] == len(actions) <= ACCEPTANCE_TICKS, "tick limit")
                require(
                    len(qpos) == len(actions) + 1 + int(log["settle"])
                    and int(log["settle"]) == SETTLE_TICKS,
                    "hold time",
                )
                if i == 0 and repredict_first:
                    with tempfile.TemporaryDirectory() as tmp:
                        trial = Path(tmp) / "trial.npz"
                        result = run_trial(sim, load(checkpoint), fruit, trial)
                        with np.load(trial, allow_pickle=False) as repeat:
                            np.testing.assert_array_equal(repeat["action"], actions)
                        require(result["stopped"] == row["stopped"], "different STOP")
                        print(
                            "First trial, predicted all actions again from RGB and measured joints."
                        )
                        layout(sim, seed, i, fruit)
                np.testing.assert_array_equal(qpos[0], sim.data.qpos)
                hold = actions[-1] if len(actions) else sim.data.ctrl.copy()
                for tick, u in enumerate(
                    np.vstack([actions, np.tile(hold, (SETTLE_TICKS, 1))]), 1
                ):
                    sim.step(u, render=False)
                    require(
                        np.array_equal(qpos[tick], sim.data.qpos),
                        f"trial {i} diverged at {tick}",
                    )
                current = final_score(sim, fruit)
                require(
                    all(row[k] == v for k, v in current.items()), f"score changed {i}"
                )
                wins += int(current["success"])
                print(i, fruit, current["success"], row["steps"])
    finally:
        sim.close()
    require(
        report["successes"] == wins
        and report["passed"] == (plan["acceptance"] and wins >= 8),
        "summary mismatch",
    )
    print("Verified", wins, "/ 10; acceptance:", plan["acceptance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repredict-first", action="store_true")
    verify(**vars(parser.parse_args()))
