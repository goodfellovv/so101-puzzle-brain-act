"""Audit an immutable pixel-v1 run using the original high-detail physics model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import (
    ACCEPTANCE_TICKS,
    SETTLE_TICKS,
    checksum,
    distribution_spec,
    final_score,
)
from sim import SCENE_PATH, Sim
from task import COMMANDS


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def repredict(folder, plan, weights, ticks, episode=0):
    """Regenerate the prefix and intervene on exactly one input, preserving state."""
    import torch

    from brain_act.pixel import load, tensor
    from pixel_layout import layout
    from pixel_render import PixelSim

    sim = PixelSim()
    actor = load(weights)
    fruit = plan["fruits"][episode]
    layout(sim, int(plan["seed"]), episode, fruit)
    results = []
    try:
        with np.load(folder / f"{episode:02d}.npz") as log, torch.inference_mode():
            command = str(log["command"])
            actions = log["action"]
            targets = log["goal"]
            hashes = log["sha256"]
            count = min(ticks, len(actions))
            for i in range(count):
                frames = sim.frames(["wrist", "top"] if i % 5 == 0 else ["wrist"])
                wrist = frames["wrist"]
                q = sim.data.qpos[sim._joint_qpos].copy()
                require(digest(wrist) == hashes[i], f"pixel mismatch {i}")
                if i in (80, 120, 225, 541):
                    # Only the instantaneous RGB is replaced. Do not feed this output to the arm.
                    saved = vars(actor.act).copy()
                    other = actor.act(
                        tensor(log["wrist0"]),
                        torch.tensor(q, dtype=torch.float32),
                        actor.goal,
                    )
                    vars(actor.act).update(saved)
                action = actor.step(command, frames.get("top"), wrist, q, i)
                np.testing.assert_array_equal(action, actions[i])
                np.testing.assert_array_equal(
                    list(vars(actor.goal).values()), targets[i]
                )
                if i in (80, 120, 225, 541):
                    np.testing.assert_array_equal(log[f"wrist{i}"], wrist)
                    results.append(
                        {
                            "tick": i,
                            "command": command,
                            "wrist_sha256": hashes[i],
                            "q": q.tolist(),
                            "goal": targets[i].tolist(),
                            "u": action.tolist(),
                            "same_state_with_wrist0": other[0].tolist(),
                            "max_change_rad": float(
                                np.abs(action - other[0].numpy()).max()
                            ),
                        }
                    )
                sim.step(action, render=False)
    finally:
        sim.close()
    print("Repredicted", count, "ticks", results[:2], flush=True)
    return {"episode": episode, "repredicted": count, "interventions": results}


def replay(sim, layout, seed, fruit, index, row, log):
    key = layout(sim, seed, index, fruit)
    q = log["qpos"]
    act = log["action"]
    n = len(act)
    require(row["index"] == index and row["key"] == key, "episode mismatch")
    require(
        str(log["command"]) == row["command"] == COMMANDS[fruit], "command mismatch"
    )
    require(
        n == row["steps"] <= ACCEPTANCE_TICKS
        and n == len(log["goal"]) == len(log["sha256"]),
        "length",
    )
    require(
        row["audit"] == {"network": n, "camera": n + int(row["stopped"])}, "call count"
    )
    require(n == ACCEPTANCE_TICKS or row["stopped"], "early termination")
    require(
        int(log["settle"]) == SETTLE_TICKS and len(q) == n + 1 + SETTLE_TICKS,
        "settling",
    )
    require(
        len(act.shape) == 2 and act.shape[1] == 6 and np.isfinite(act).all(),
        "action shape",
    )
    goal = log["goal"]
    prev = None
    for j, (start, event, target) in enumerate(row["decisions"]):
        next_start = row["decisions"][j + 1][0] if j + 1 < len(row["decisions"]) else n
        if event == "stop":
            require(start == n and row["stopped"], "invalid stop")
        else:
            require((goal[start:next_start] == target).all(), "mutating target")
            if event == "retry":
                require(prev == target, "retry changed goal")
            if event == "skip":
                require(prev[0] != target[0], "skip reused cube")
            prev = target
    np.testing.assert_array_equal(q[0], sim.data.qpos)
    for k in range(n + SETTLE_TICKS):
        if k < n:
            sim.step(act[k], render=False)
        else:
            sim.advance()
        require(
            np.array_equal(q[k + 1], sim.data.qpos), f"trajectory mismatch {index}/{k}"
        )
    check = final_score(sim, fruit)
    check["success"] = bool(row["stopped"] and check["success"])
    require(all(row[k] == v for k, v in check.items()), "score mismatch")
    print(index, fruit, n, check["success"], flush=True)
    return int(check["success"])


def verify(folder, checkpoint, prefix=226, partial=False, episode=0):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    require(
        plan["factory"] == "brain_act.pixel:load"
        and plan["distribution"] == "pixel-v1",
        "policy",
    )
    require(plan["scene"] == checksum(SCENE_PATH), "scene changed")
    require(list(plan["weights"].values()) == [checksum(checkpoint)], "weights changed")
    require(
        len(plan["fruits"]) == 10 and set(plan["fruits"]) == set(COMMANDS), "coverage"
    )
    layout, meta = distribution_spec("pixel-v1")
    require(all(plan.get(k) == v for k, v in meta.items()), "distribution changed")
    if not partial:
        require(report["complete"] and len(report["trials"]) == 10, "incomplete")
    require(0 <= episode < len(report["trials"]), "episode out of range")
    trace = repredict(folder, plan, checkpoint, prefix, episode) if prefix else {}
    sim = Sim(render=False)
    wins = 0
    try:
        for i, row in enumerate(report["trials"]):
            with np.load(folder / f"{i:02}.npz") as log:
                wins += replay(
                    sim, layout, int(plan["seed"]), plan["fruits"][i], i, row, log
                )
    finally:
        sim.close()
    require(
        report["successes"] == wins
        and report["passed"]
        == (plan["acceptance"] and report["complete"] and wins >= 7),
        "total",
    )
    return dict(
        seed=plan["seed"],
        episodes=len(report["trials"]),
        successes=wins,
        commands=sum(r["steps"] for r in report["trials"]),
        **trace,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--prefix", type=int, default=226)
    p.add_argument("--episode", type=int, default=0, help="Closed-loop replay index")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--output", type=Path)
    options = vars(p.parse_args())
    out = options.pop("output")
    data = verify(**options)
    if out:
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print("Verified", data["successes"], "/", data["episodes"])
