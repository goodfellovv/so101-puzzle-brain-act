"""Audit a saved evaluate.py series by replaying actions in an unmodified scene."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from evaluate import (
    ACCEPTANCE_TICKS,
    SETTLE_TICKS,
    checksum,
    distribution_spec,
    final_score,
    run_trial,
)
from sim import JOINTS, SCENE_PATH, Sim
from task import COMMANDS


def require(condition, message):
    if not condition:
        raise ValueError(message)


class RecordCommands:
    """Observe raw predictions during an independent replay, without changing output."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        self.policy.reset()
        self.windows = []
        self.raw = []

    def __call__(self, obs):
        output = self.policy(obs)
        self.windows.append(
            {
                "decision": getattr(self.policy, "decision", None),
                "ticks": 0 if output is None else len(output),
            }
        )
        if output is not None:
            self.raw.append(output.copy())
        return output

    def compare(self, actions, low, high):
        raw = (
            np.concatenate(self.raw, axis=0)[: len(actions)]
            if self.raw
            else np.empty((0, 6))
        )
        np.testing.assert_array_equal(np.clip(raw, low, high), actions)
        diff = np.abs(raw - actions)
        return {
            "observations": len(self.windows),
            "windows": self.windows,
            "clipped_per_joint": (diff > 0).sum(0).tolist(),
            "clipped_ticks": int((diff > 0).any(1).sum()),
            "max_change_rad": diff.max(0, initial=0).tolist(),
            "max_change_degrees": np.rad2deg(diff.max(0, initial=0)).tolist(),
        }


def verify(folder, checkpoint, repredict_first=False, audit=None):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    seed = int(plan["seed"])
    fruits = plan["fruits"]
    require(
        plan["scene"] == checksum(SCENE_PATH) and not plan["light_render"],
        "scene differs",
    )
    arrange, metadata = distribution_spec(plan.get("distribution", "scatter"))
    require(
        all(plan.get(k) == v for k, v in metadata.items()), "layout generator differs"
    )
    if plan["factory"] == "brain_act.transfer:load":
        from brain_act.transfer import load
    elif plan["factory"] == "brain_act.free_vla:load":
        from brain_act.free_vla import load
    elif plan["factory"] == "brain_act.hierarchy:load":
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
    stats = {"joint_order": list(JOINTS), "limits": []}
    sim = Sim(render=repredict_first)
    low, high = np.array([sim.model.actuator(j).ctrlrange for j in JOINTS]).T
    try:
        for i, (fruit, row) in enumerate(zip(fruits, report["trials"], strict=True)):
            key = arrange(sim, seed, i, fruit)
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
                stats["limits"].append(
                    {
                        "index": i,
                        "joint_at_limit_ticks": ((actions == low) | (actions == high))
                        .sum(0)
                        .tolist(),
                        "clipped_ticks": row["clipped_ticks"],
                    }
                )
                if i == 0 and repredict_first:
                    with tempfile.TemporaryDirectory() as tmp:
                        trial = Path(tmp) / "trial.npz"
                        actor = RecordCommands(load(checkpoint))
                        result = run_trial(sim, actor, fruit, trial)
                        stats["first_repredicted"] = actor.compare(actions, low, high)
                        require(
                            stats["first_repredicted"]["clipped_ticks"]
                            == row["clipped_ticks"],
                            "different clipping",
                        )
                        with np.load(trial, allow_pickle=False) as repeat:
                            np.testing.assert_array_equal(repeat["action"], actions)
                        require(result["stopped"] == row["stopped"], "different STOP")
                        if "terminal_decision" in row:
                            decision = actor.windows[-1]["decision"]
                            require(
                                (decision[0] if decision else None) == row["terminal_decision"],
                                "different terminal decision",
                            )
                        print(
                            "First trial, predicted all actions again from RGB and measured joints."
                        )
                        arrange(sim, seed, i, fruit)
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
    if audit is not None:
        audit.write_text(
            json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    print("Verified", wins, "/ 10; acceptance:", plan["acceptance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repredict-first", action="store_true")
    parser.add_argument(
        "--audit",
        type=Path,
        help="Save actuator limits and optional raw first-episode differences",
    )
    verify(**vars(parser.parse_args()))
